#!/usr/bin/env python3
"""Find moments in videos by words that were SAID (speech recognition with Whisper).

  python findspeech.py "milk, call me back" ~/Videos
  python findspeech.py "good morning" ~/Videos --lang en -d 2026-10-20..2026-10-29 -t 06:00-09:00 -n 10
  python findspeech.py "молоко" ~/Videos --lang ru,en --all --index off
  python findspeech.py "" ~/Videos --index only        # just transcribe (build the index)

How it works
  1. Each video's audio is decoded by ffmpeg. Clips with no audible sound are skipped without
     running the model (surveillance clips are mostly silence), the rest go through voice-activity
     detection and Whisper, which gives every word a timestamp and a confidence.
  2. Transcripts are stored in a local SQLite database (default ~/.cache/findmoment/speech.db),
     so every video is transcribed only once. Searching then needs no speech recognition at all.
  3. Your words are matched against the transcripts (tolerating recognition errors unless
     --match exact) and each hit is exported like findmoment.py does: a frame (.jpg) plus a video
     clip (.mp4) around the moment, named with the real recording date and time.

Videos are handled newest first and filtered with the same -d / -t options as findmoment.py.

Query syntax: separate words or phrases with commas. "good morning, milk" looks for the phrase
"good morning" OR the word "milk". With --all every term must be said within --window seconds.
"""
import argparse
import collections
import concurrent.futures as cf
import difflib
import hashlib
import itertools
import json
import os
import re
import sqlite3
import subprocess
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np

import common
from common import (DEFAULT_CACHE, cut_clip, dedupe, emit, ffmpeg_exe, find_videos, parse_dates, parse_range,
                    recording_start, save_frame, stamp)

CACHE_VERSION = "s2"          # bump when transcription settings change, to invalidate old transcripts
SAMPLE_RATE = 16000
SOUND_DB = -40.0              # a 0.4 s window louder than this (dBFS) counts as "some sound"
MAX_WORD_GAP = 2.0            # seconds allowed between the words of a phrase
HALLUCINATIONS = {            # typical Whisper inventions on noise; dropped when the model is unsure
    "thank you", "thanks for watching", "thank you for watching", "you", "bye", "bye bye",
    "субтитры сделал dimatorzok", "продолжение следует", "спасибо за просмотр",
    "תודה על הצפייה", "תרגום וכתוביות",
}


# ------------------------------------------------------------------ text normalisation / query

_FINAL_FORMS = str.maketrans("ךםןףץ", "כמנפצ")  # Hebrew final letters -> regular letters


def norm(word):
    """Lower-case, drop accents / diacritics / vowel marks / punctuation (works across scripts)."""
    w = unicodedata.normalize("NFKD", word.lower().translate(_FINAL_FORMS))
    w = "".join(c for c in w if not unicodedata.combining(c))
    return re.sub(r"[\W_]+", "", w)


def parse_query(text):
    """'good morning, milk' -> [('good morning', ['good', 'morning']), ('milk', ['milk'])]"""
    terms = []
    for part in re.split(r"[,;\n]+", text):
        part = part.strip().strip("\"'«»“”„")
        toks = [t for t in (norm(x) for x in part.split()) if t]
        if toks:
            terms.append((part, toks))
    return terms


# ------------------------------------------------------------------ transcript store

class Store:
    """SQLite transcripts: videos (one row per transcribed file) and words (with timestamps)."""

    def __init__(self, path):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS videos(key TEXT PRIMARY KEY, path TEXT, duration REAL, lang TEXT,
                                              model TEXT, speech_s REAL, status TEXT, done_at REAL);
            CREATE TABLE IF NOT EXISTS words(key TEXT, idx INTEGER, seg INTEGER, start REAL, end REAL,
                                             word TEXT, norm TEXT, prob REAL, PRIMARY KEY(key, idx));
            CREATE INDEX IF NOT EXISTS words_norm ON words(norm);
            CREATE TEMP TABLE IF NOT EXISTS sel(key TEXT PRIMARY KEY);
        """)

    def done_keys(self, keys):
        done = set()
        keys = list(keys)
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            q = ",".join("?" * len(chunk))
            done.update(r[0] for r in self.db.execute(f"SELECT key FROM videos WHERE key IN ({q})", chunk))
        return done

    def save_video(self, key, path, duration, lang, model, speech_s, status, words):
        with self.db:
            self.db.execute("DELETE FROM words WHERE key=?", (key,))
            self.db.execute("INSERT OR REPLACE INTO videos VALUES (?,?,?,?,?,?,?,?)",
                            (key, str(path), duration, lang, model, speech_s, status, datetime.now().timestamp()))
            self.db.executemany("INSERT INTO words VALUES (?,?,?,?,?,?,?,?)",
                                [(key, i, seg, s, e, w, norm(w), p) for i, (seg, s, e, w, p) in enumerate(words)])

    def select(self, keys):
        with self.db:
            self.db.execute("DELETE FROM sel")
            self.db.executemany("INSERT OR IGNORE INTO sel VALUES (?)", [(k,) for k in keys])

    def vocabulary(self):
        return [r[0] for r in self.db.execute(
            "SELECT DISTINCT norm FROM words WHERE key IN (SELECT key FROM sel) AND norm != ''")]

    def occurrences(self, norms):
        q = ",".join("?" * len(norms))
        return self.db.execute(
            f"SELECT key, idx, seg, start, end, prob, norm FROM words "
            f"WHERE norm IN ({q}) AND key IN (SELECT key FROM sel)", list(norms)).fetchall()

    def following(self, key, idx, count):
        return self.db.execute("SELECT idx, norm, start, end, prob FROM words WHERE key=? AND idx>? AND idx<=? "
                               "ORDER BY idx", (key, idx, idx + count)).fetchall()

    def segment_words(self, key, seg):
        return self.db.execute("SELECT idx, word FROM words WHERE key=? AND seg=? ORDER BY idx", (key, seg)).fetchall()


def video_key(video, model, lang_arg, vocab=""):
    """Identity of one transcript: anything that changes the text Whisper produces must be in here."""
    st = video.stat()
    raw = f"{CACHE_VERSION}|{video.resolve()}|{st.st_mtime_ns}|{st.st_size}|{model}|{lang_arg}|{vocab.strip().lower()}"
    return hashlib.sha1(raw.encode()).hexdigest()


# ------------------------------------------------------------------ audio

def load_audio(path):
    """Mono 16 kHz float32 samples, or None when the file has no audio."""
    r = subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-i", str(path), "-vn", "-sn", "-ac", "1",
                        "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return np.frombuffer(r.stdout, np.float32) if r.stdout else None


def has_sound(audio, window=0.4, thresh_db=SOUND_DB):
    n = int(window * SAMPLE_RATE)
    frames = len(audio) // n
    if frames == 0:
        return False
    x = audio[:frames * n].reshape(frames, n)
    db = 20 * np.log10(np.sqrt((x ** 2).mean(axis=1)) + 1e-9)
    return bool((db > thresh_db).any())


def prepare(video):
    """(duration, audio or None, status) - runs in a worker thread so decoding overlaps transcription."""
    audio = load_audio(video)
    if audio is None:
        return 0.0, None, "nosound"
    dur = len(audio) / SAMPLE_RATE
    return (dur, audio, "ok") if has_sound(audio) else (dur, None, "silent")


def prepared(videos, workers, ahead=12):
    """Yield (video, (duration, audio, status)) in order while decoding a few videos ahead."""
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        it = iter(videos)
        pending = collections.deque((v, ex.submit(prepare, v)) for v in itertools.islice(it, ahead))
        while pending:
            v, fut = pending.popleft()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(prepare, nxt)))
            yield v, fut.result()


# ------------------------------------------------------------------ transcription

def loud_regions(audio, thresh_db=SOUND_DB, window=0.25, merge_gap=1.0, pad=0.6):
    """[(raw_start, raw_end, padded_start, padded_end)] for stretches of audible sound."""
    n = int(window * SAMPLE_RATE)
    frames = len(audio) // n
    if frames == 0:
        return []
    x = audio[:frames * n].reshape(frames, n)
    db = 20 * np.log10(np.sqrt((x ** 2).mean(axis=1)) + 1e-9)
    regions = []
    for f in np.where(db > thresh_db)[0]:
        s, e = f * window, (f + 1) * window
        if regions and s - regions[-1][1] <= merge_gap:
            regions[-1][1] = e
        else:
            regions.append([s, e])
    total = len(audio) / SAMPLE_RATE
    return [(s, e, max(0.0, s - pad), min(total, e + pad)) for s, e in regions]


class Transcriber:
    """Whisper through faster-whisper, tuned for quiet surveillance audio.

    Pass 1 runs with voice-activity detection (accurate timestamps, no invented words in silence).
    Silero VAD misses very short isolated words ("milk"), so a recovery pass re-checks loud stretches
    that pass 1 skipped, without VAD but with stricter confidence limits.

    Speed settings (they do not change what is stored, only how fast it is found):
      beam      5 = Whisper's default; 1 = greedy decoding (about 2x faster, but changes about half of the words
                on noisy audio, so it is opt-in)
      recovery  "batch": all skipped loud stretches of a clip are packed into one buffer and decoded together
                (Whisper always processes a full 30 s window, so one call per stretch wasted most of the time);
                "each": one call per stretch (the old behaviour); "off": no recovery pass
    """
    MAX_BUFFER = 28.0      # seconds of sound packed into one recovery buffer
    GAP = 0.8              # seconds of silence between stretches inside a buffer

    def __init__(self, model_name, langs, prompt, threads, beam=5, recovery="batch", device="cpu", fallback=False):
        from faster_whisper import WhisperModel
        self.name, self.langs, self.prompt = model_name, langs, prompt
        self.beam, self.recovery, self.fallback = beam, recovery, fallback
        # int8 on the CPU is CTranslate2's fast path there; the Apple GPU backend is experimental (float16)
        self.model = WhisperModel(model_name, device=device, cpu_threads=threads,
                                  compute_type="float16" if device == "mps" else "int8")

    def language_for(self, audio):
        """One language for the whole clip: the only one allowed, else the most likely (of the allowed).

        Decided once on the loud parts of the clip, so the short recovery passes cannot each guess their
        own language from a second or two of sound (which is unreliable).
        """
        if self.langs and len(self.langs) == 1:
            return self.langs[0]
        parts = [audio[int(ps * SAMPLE_RATE):int(pe * SAMPLE_RATE)] for _, _, ps, pe in loud_regions(audio)]
        sample = np.concatenate(parts)[:30 * SAMPLE_RATE] if parts else audio[:30 * SAMPLE_RATE]
        try:
            _, _, probs = self.model.detect_language(sample, vad_filter=False)
        except Exception:
            return self.langs[0] if self.langs else None
        ranked = sorted(probs, key=lambda x: -x[1])
        if self.langs:
            ranked = [x for x in ranked if x[0] in self.langs]
            return ranked[0][0] if ranked else self.langs[0]
        return ranked[0][0] if ranked else None

    def _decode(self, audio, lang, vad):
        return self.model.transcribe(
            audio, language=lang, word_timestamps=True, vad_filter=vad,
            vad_parameters={"min_silence_duration_ms": 500} if vad else None,
            condition_on_previous_text=False, initial_prompt=self.prompt or None, beam_size=self.beam,
            # no temperature fallback: on noise it re-decodes the same audio up to six times for nothing
            temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0) if self.fallback else 0.0)

    @staticmethod
    def _keep(seg, vad):
        """Drop segments that look like noise or like Whisper's usual inventions."""
        strict_ok = vad or (seg.no_speech_prob <= 0.5 and seg.avg_logprob >= -1.0)
        junk = seg.no_speech_prob > 0.7 and seg.avg_logprob < -1.0
        invented = norm(seg.text) in {norm(h) for h in HALLUCINATIONS} and seg.avg_logprob < -0.4
        return strict_ok and not junk and not invented and seg.avg_logprob >= -1.6

    def _pass(self, audio, lang, vad):
        """-> (detected language, [(segment, [(start, end, word, prob)])], speech seconds), times within `audio`."""
        segments, info = self._decode(audio, lang, vad)
        out, speech = [], 0.0
        for seg in segments:
            if not self._keep(seg, vad):
                continue
            words = [(float(w.start), float(w.end), w.word.strip(), float(w.probability))
                     for w in (seg.words or []) if vad or w.probability >= 0.25]
            if words:
                out.append(words)
                speech += max(0.0, seg.end - seg.start)
        return info.language, out, speech

    def _recover(self, audio, lang, covered):
        """Words in loud stretches that pass 1 skipped -> ([word lists], speech seconds)."""
        todo = [r for r in loud_regions(audio)
                if r[1] - r[0] >= 0.2 and not any(r[0] < ce and r[1] > cs for cs, ce in covered)]
        if self.recovery == "each":
            todo = todo[:10]                                  # the old per-stretch behaviour, capped
            groups = [[(r, 0.0)] for r in todo]
        else:
            todo, groups, cur, used = todo[:40], [], [], 0.0
            for r in todo:
                length = r[3] - r[2]
                if cur and used + length + self.GAP > self.MAX_BUFFER:
                    groups.append(cur); cur, used = [], 0.0
                cur.append((r, used)); used += length + self.GAP
            if cur:
                groups.append(cur)
        found, speech = [], 0.0
        for group in groups:
            pieces = []
            for (raw_s, raw_e, ps, pe), _ in group:
                pieces += [audio[int(ps * SAMPLE_RATE):int(pe * SAMPLE_RATE)], np.zeros(int(self.GAP * SAMPLE_RATE), np.float32)]
            _, segs, sp = self._pass(np.concatenate(pieces), lang, vad=False)
            speech += sp
            for words in segs:          # map buffer time back to clip time, one word list per stretch
                per = collections.defaultdict(list)
                for s0, e0, w, p in words:
                    i = max((i for i, (_, off) in enumerate(group) if off <= s0), default=0)
                    (raw_s, raw_e, ps, _), off = group[i]
                    mapped = lambda t: min(max(ps + t - off, raw_s), raw_e)   # snapped into the stretch
                    per[i].append((mapped(s0), mapped(e0), w, p))
                found += [per[i] for i in sorted(per)]
        return found, speech

    def run(self, audio):
        """-> (language, speech seconds, [(segment, start, end, word, probability)])."""
        lang = self.language_for(audio)
        detected, segs, speech = self._pass(audio, lang, vad=True)
        lang = lang or detected
        if self.recovery != "off":
            covered = [(w[0] - 0.3, w[1] + 0.3) for seg in segs for w in seg]
            extra, sp = self._recover(audio, lang, covered)
            segs += extra
            speech += sp
        segs.sort(key=lambda seg: seg[0][0])
        words = [(n, s, e, w, p) for n, seg in enumerate(segs) for (s, e, w, p) in seg]
        return (lang or detected) if words else None, speech, words


# ------------------------------------------------------------------ matching

def candidates(token, vocab, fuzzy, cutoff):
    """{normalised word: similarity} for a query token, including near misses when fuzzy."""
    found = {token: 1.0}
    if fuzzy and len(token) >= 4:
        for w in difflib.get_close_matches(token, vocab, n=30, cutoff=cutoff):
            found[w] = max(found.get(w, 0.0), difflib.SequenceMatcher(None, token, w).ratio())
    return found


def find_term(store, tokens, vocab, fuzzy, cutoff):
    """All occurrences of a word / phrase: dicts with key, start, end, score, idxs, seg."""
    options = [candidates(t, vocab, fuzzy, cutoff) for t in tokens]
    out = []
    for key, idx, seg, start, end, prob, wnorm in store.occurrences(list(options[0])):
        sims, probs, idxs, last_end, ok = [options[0][wnorm]], [prob], [idx], end, True
        if len(tokens) > 1:
            rows = store.following(key, idx, len(tokens) - 1)
            if len(rows) < len(tokens) - 1:
                continue
            for opt, (i2, n2, s2, e2, p2) in zip(options[1:], rows):
                if n2 not in opt or s2 - last_end > MAX_WORD_GAP:
                    ok = False
                    break
                sims.append(opt[n2]); probs.append(p2); idxs.append(i2); last_end = e2
            if not ok:
                continue
        score = sum(s * p for s, p in zip(sims, probs)) / len(sims)
        out.append({"key": key, "start": start, "end": last_end, "score": score, "idxs": idxs, "seg": seg,
                    "anchor": (start + last_end) / 2})
    return out


def combine_all(per_term, window):
    """--all: events where every term occurs within `window` seconds of an occurrence of the first."""
    by_key = [collections.defaultdict(list) for _ in per_term]
    for ti, occs in enumerate(per_term):
        for o in occs:
            by_key[ti][o["key"]].append(o)
    events = []
    for o in per_term[0]:
        picks = [o]
        for ti in range(1, len(per_term)):
            near = [p for p in by_key[ti].get(o["key"], []) if abs(p["start"] - o["start"]) <= window]
            if not near:
                break
            picks.append(max(near, key=lambda p: p["score"]))
        else:
            best = max(picks, key=lambda p: p["score"])      # frame on the most certain word, clip spans all
            events.append({"key": o["key"], "start": min(p["start"] for p in picks),
                           "end": max(p["end"] for p in picks), "score": min(p["score"] for p in picks),
                           "idxs": sorted({i for p in picks for i in p["idxs"]}), "seg": best["seg"],
                           "anchor": best["anchor"]})
    return events


def snippet(store, key, seg, marked):
    """Text of the sentence around the hit plus [start, end] character ranges of the matched words."""
    words = store.segment_words(key, seg)
    pos = next((n for n, (i, _) in enumerate(words) if i in marked), 0)
    words = words[max(0, pos - 12): pos + 13]
    text, marks = "", []
    for i, w in words:
        if text:
            text += " "
        if i in marked:
            marks.append([len(text), len(text) + len(w)])
        text += w
    return text, marks


def transcribe_one(store, key, video, get_transcriber, model):
    """Transcribe a single video into the store (used when a few specific videos are needed)."""
    dur, audio, status = prepare(video)
    if status != "ok":
        store.save_video(key, video, dur, None, model, 0.0, status, [])
        return status
    lang, speech, words = get_transcriber().run(audio)
    store.save_video(key, video, dur, lang, model, speech, "speech" if words else "nospeech", words)
    return "ok"


def match_near(store, key, terms, t, window, fuzzy=True, similarity=0.8, require_all=False, min_score=0.1):
    """Were the words of `terms` said within `window` seconds of time `t` in transcript `key`?

    -> None, or {"score", "snippet", "marks"} for the best match. With `require_all` every term must occur.
    """
    store.select([key])
    vocab = store.vocabulary() if fuzzy else []
    lo, hi = t - window, t + window
    picks = []
    for _, toks in terms:
        near = [o for o in find_term(store, toks, vocab, fuzzy, similarity)
                if o["score"] >= min_score and o["end"] >= lo and o["start"] <= hi]
        if near:
            picks.append(max(near, key=lambda o: o["score"]))
        elif require_all:
            return None
    if not picks:
        return None
    best = max(picks, key=lambda p: p["score"])
    text, marks = snippet(store, key, best["seg"], {i for p in picks for i in p["idxs"]})
    return {"score": min(p["score"] for p in picks) if require_all else best["score"], "snippet": text, "marks": marks}


# ------------------------------------------------------------------ main

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", help='words or phrases that were said, separated by commas ("" with --index only)')
    ap.add_argument("folder", type=Path, help="folder with videos")
    ap.add_argument("-n", "--num", type=int, default=20, help="number of best moments to return (default 20)")
    ap.add_argument("-o", "--out", type=Path, default=Path("found"), help="output folder (default: ./found)")
    ap.add_argument("-d", "--date", type=parse_dates, metavar="DATES",
                    help="only videos from these dates: 2026-12-18, 2026-12-01..2026-12-18, 2026-12-01.. or ..2026-12-18")
    ap.add_argument("-t", "--time", type=parse_range, metavar="HH:MM-HH:MM",
                    help="only videos whose time of day is in this range, every day (22:00-02:00 wraps midnight)")
    ap.add_argument("--lang", default="auto",
                    help="spoken language: auto, a code such as en / ru / he, or several, e.g. ru,en (default: auto)")
    ap.add_argument("--model", default="small",
                    help="Whisper model: tiny, base, small (default), medium, large-v3-turbo, ...")
    ap.add_argument("--vocab", default="", help="names or unusual words to help recognition, e.g. 'Dima, Nastya'")
    ap.add_argument("--match", choices=["fuzzy", "exact"], default="fuzzy",
                    help="fuzzy tolerates recognition errors (default) or exact words only")
    ap.add_argument("--similarity", type=float, default=0.8, help="minimum spelling similarity for fuzzy (default 0.8)")
    ap.add_argument("--all", action="store_true", help="require every comma-separated term, within --window seconds")
    ap.add_argument("--window", type=float, default=30.0, help="seconds for --all (default 30)")
    ap.add_argument("--index", choices=["auto", "only", "off"], default="auto",
                    help="auto: transcribe videos not yet done, then search (default); only: just transcribe; "
                         "off: search already transcribed videos only (instant)")
    ap.add_argument("--min-score", type=float, default=0.1, help="drop matches below this confidence (default 0.1)")
    ap.add_argument("--pad", type=float, default=3.0, help="seconds of video before and after the words (default 3)")
    ap.add_argument("--min-gap", type=float, default=5.0, help="min seconds between results in one video (default 5)")
    ap.add_argument("--no-cache", action="store_true",
                    help="ignore saved transcripts: transcribe everything again and save nothing")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE, help=f"cache folder (default: {DEFAULT_CACHE})")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for Whisper (default: all cores, max 8)")
    ap.add_argument("--device", choices=["cpu", "mps"], default="cpu",
                    help="cpu (default) or mps = Apple GPU: about 10x faster and leaves the CPU free, but experimental "
                         "(float16), and its transcripts differ from the CPU's")
    ap.add_argument("--beam", type=int, default=5,
                    help="decoding beam size: 5 = Whisper's default (default); 1 = greedy, about 2x faster but it "
                         "changes about half of the words on noisy audio")
    ap.add_argument("--recovery", choices=["batch", "each", "off"], default="batch",
                    help="second pass for short words that voice detection skips: batch (default, fast), "
                         "each (one call per sound, slow), off (fastest, may miss isolated short words)")
    ap.add_argument("--run-dir", type=Path, default=None, help="save this run's results exactly here")
    ap.add_argument("--events", action="store_true", help="print progress and results as JSON lines (for the GUI)")
    return ap


def index_videos(videos, store, keys, args, langs):
    """Transcribe the videos that have no transcript yet. Returns a summary dict."""
    done = store.done_keys(keys.values())
    todo = [v for v in videos if keys[v] not in done]
    summary = {"reused": len(videos) - len(todo), "transcribed": 0, "silent": 0, "failed": 0, "todo": len(todo)}
    if not todo:
        return summary
    emit("stage", name="transcribing", todo=len(todo), reused=summary["reused"])
    transcriber = None
    threads = args.threads or min(8, os.cpu_count() or 4)
    for n, (video, (dur, audio, status)) in enumerate(prepared(todo, workers=min(6, os.cpu_count() or 2)), 1):
        emit("progress", index=n, total=len(todo), video=video.name)
        if not common.EVENTS:
            print(f"\r[{n}/{len(todo)}] {video.name}   ", end="", file=sys.stderr)
        key = keys[video]
        if status != "ok":
            store.save_video(key, video, dur, None, args.model, 0.0, status, [])
            summary["silent"] += 1
            continue
        if transcriber is None:
            emit("stage", name="loading model")
            try:
                transcriber = Transcriber(args.model, langs, args.vocab, threads, args.beam, args.recovery, args.device)
            except Exception as e:  # noqa: BLE001 - nothing can be transcribed without the model
                sys.exit(f"Could not load the Whisper model '{args.model}': {type(e).__name__}: {e}\n"
                         f"Check the model name and the internet connection (models are downloaded on first use).")
            emit("stage", name="transcribing", todo=len(todo), reused=summary["reused"])
        try:
            lang, speech, words = transcriber.run(audio)
            store.save_video(key, video, dur, lang, args.model, speech, "speech" if words else "nospeech", words)
            summary["transcribed"] += 1
        except Exception as e:  # noqa: BLE001 - one bad file must not stop the whole run
            print(f"\nfailed to transcribe {video.name}: {type(e).__name__}: {e}", file=sys.stderr)
            summary["failed"] += 1
    if not common.EVENTS:
        print(file=sys.stderr)
    return summary


def main():
    args = build_parser().parse_args()
    common.EVENTS = args.events
    if args.index != "only" and not parse_query(args.text):
        sys.exit("Enter the words or phrases to search for")
    langs = None if args.lang.strip().lower() == "auto" else [x.strip().lower() for x in args.lang.split(",") if x.strip()]
    lang_arg = ",".join(langs) if langs else "auto"

    videos = find_videos(args.folder, args.out, args.date, args.time)
    slug = re.sub(r"[^\w]+", "-", (args.text or "index").lower()).strip("-")[:40] or "query"
    run_dir = args.run_dir or args.out / f"{datetime.now():%Y%m%d-%H%M%S}_{slug}"
    emit("start", videos=len(videos), run_dir=str(run_dir.resolve()))

    store = Store(":memory:" if args.no_cache else args.cache_dir / "speech.db")
    keys = {v: video_key(v, args.model, lang_arg, args.vocab) for v in videos}

    summary = {"reused": len(store.done_keys(keys.values())), "transcribed": 0, "silent": 0, "failed": 0, "todo": 0}
    if args.index != "off":
        summary = index_videos(videos, store, keys, args, langs)
    done = store.done_keys(keys.values())
    summary["searched"], summary["videos"] = len(done), len(videos)
    emit("summary", **summary)
    if args.index == "only":
        print(f"Indexed {summary['transcribed']} with speech, {summary['silent']} silent, "
              f"{summary['reused']} already done, {summary['failed']} failed.", file=sys.stderr)
        emit("done", saved=0, total=0, run_dir=str(run_dir.resolve()))
        return
    if len(done) < len(videos):
        print(f"note: searched {len(done)} of {len(videos)} videos that have transcripts "
              f"(use --index auto to transcribe the rest)", file=sys.stderr)

    emit("stage", name="searching")
    by_key = {keys[v]: (vi, v) for vi, v in enumerate(videos)}
    store.select([k for k in keys.values() if k in done])
    vocab = store.vocabulary() if args.match == "fuzzy" else []
    terms = parse_query(args.text)
    per_term = []
    for label, toks in terms:
        occ = find_term(store, toks, vocab, args.match == "fuzzy", args.similarity)
        for o in occ:
            o["label"] = label
        per_term.append(occ)
    events = combine_all(per_term, args.window) if args.all and len(terms) > 1 else [o for occ in per_term for o in occ]
    for e in events:
        e.setdefault("label", ", ".join(l for l, _ in terms) if args.all else None)
    events = [e for e in events if e["score"] >= args.min_score]
    ranked = dedupe([(e["score"], by_key[e["key"]][0], e["anchor"], e) for e in events], args.min_gap, limit=args.num)
    ranked.sort(key=lambda h: -h[0])

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps(
        {"prompt": args.text, "folder": str(args.folder.resolve()), "engine": "speech"}))
    emit("stage", name="exporting")
    saved, results = 0, []
    for rank, (score, vi, mid, e) in enumerate(ranked, 1):   # mid = time of the frame
        v = videos[vi]
        when = datetime.fromtimestamp(recording_start(v) + mid)
        base = f"{rank:02d}_{score:.3f}_{when:%Y-%m-%d_%H-%M-%S}_{v.stem}"
        emit("export", done=rank - 1, total=len(ranked))
        text, marks = snippet(store, e["key"], e["seg"], set(e["idxs"]))
        try:
            save_frame(v, mid, run_dir / f"{base}.jpg")
            cut_clip(v, (e["start"] + e["end"]) / 2, args.pad + (e["end"] - e["start"]) / 2, run_dir / f"{base}.mp4")
        except subprocess.CalledProcessError:
            for ext in (".jpg", ".mp4"):
                (run_dir / f"{base}{ext}").unlink(missing_ok=True)
            print(f"failed to export {v.name} @ {stamp(mid)}, skipped", file=sys.stderr)
            continue
        saved += 1
        res = {"rank": rank, "score": round(score, 4), "when": f"{when:%Y-%m-%d %H:%M:%S}", "video": str(v),
               "offset": round(mid, 1), "jpg": f"{base}.jpg", "mp4": f"{base}.mp4",
               "snippet": text, "marks": marks, "matched": e.get("label")}
        results.append(res)
        if common.EVENTS:
            emit("result", **res)
        else:
            print(f"{score:.3f}  {when:%Y-%m-%d %H:%M:%S}  {v}  @ {stamp(mid)}  \"{text}\"")
    (run_dir / "results.json").write_text(json.dumps(results))
    print(f"{saved}/{len(ranked)} moment(s) saved to {run_dir}", file=sys.stderr)
    emit("done", saved=saved, total=len(ranked), run_dir=str(run_dir.resolve()))


if __name__ == "__main__":
    main()
