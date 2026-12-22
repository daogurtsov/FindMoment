#!/usr/bin/env python3
"""Find moments in videos by a text prompt (CLIP semantic search).

  python findmoment.py "a dog catching a frisbee" videos/
  python findmoment.py "a dog catching a frisbee" videos/ -n 10 -o found

Videos in the folder are sorted by modification date and searched newest first.
For every match, the frame (.jpg) and a video fragment around it (.mp4) are copied
to the output folder (default ./found) as <rank>_<score>_<recording date>_<recording time>_<video>.{jpg,mp4}.

Use -n for the N best moments, or --threshold for all moments scoring above a cutoff
(capped by --max). With neither, the 20 best moments are returned. Each run saves into its
own subfolder of the output folder, so earlier results are never overwritten.

Speed: frames are decoded by ffmpeg (software by default, --hw for VideoToolbox),
already downscaled to 224x224, in a background thread while the GPU runs CLIP in fp16.
"""
import argparse
import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

import common
from common import (DEFAULT_CACHE, VIDEO_EXTS, cut_clip, dedupe, emit, ffmpeg_exe, find_videos, parse_dates, parse_range,
                    recording_start, save_frame, stamp)

MODEL = "openai/clip-vit-base-patch32"
SIZE = 224
CACHE_VERSION = "v1"  # bump when frame sampling/cropping changes, to invalidate old caches
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE != "cpu" else torch.float32
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)




def decode(path, every, batch, hw):
    """Yield (start_index, uint8 array [N,224,224,3]) from one video via ffmpeg.

    Raises RuntimeError (with ffmpeg's message) if ffmpeg exits with an error.
    """
    cmd = [ffmpeg_exe(), "-loglevel", "error"]
    if hw:
        cmd += ["-hwaccel", "videotoolbox"]
    cmd += ["-i", str(path), "-an", "-sn",
            "-vf", f"fps=1/{every},scale={SIZE}:{SIZE}:force_original_aspect_ratio=increase,crop={SIZE}:{SIZE}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    frame_bytes = SIZE * SIZE * 3
    idx = 0
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
        try:
            while True:
                data = proc.stdout.read(frame_bytes * batch)
                n = len(data) // frame_bytes
                if n == 0:
                    break
                yield idx, np.frombuffer(data[:n * frame_bytes], np.uint8).reshape(n, SIZE, SIZE, 3)
                idx += n
            rc = proc.wait()
        finally:
            proc.stdout.close()
            proc.kill()
            proc.wait()
        if rc != 0:
            err.seek(0)
            msg = err.read().decode(errors="replace").strip().splitlines()
            raise RuntimeError(f"ffmpeg exit {rc} after ~{stamp(idx * every)}: {msg[-1] if msg else 'no message'}")


def cache_file(cache_dir, video, every):
    """One small file per video, keyed by path, mtime, size, sampling interval and model."""
    st = video.stat()
    key = f"{CACHE_VERSION}|{video.resolve()}|{st.st_mtime_ns}|{st.st_size}|{every:.6f}|{MODEL}|{SIZE}"
    h = hashlib.sha1(key.encode()).hexdigest()
    return cache_dir / h[:2] / f"{h}.npy"


def load_cache(path):
    try:
        feats = np.load(path)
        return feats if feats.ndim == 2 and len(feats) > 0 else None
    except Exception:
        return None  # missing or corrupt: just recompute


def save_cache(path, feats):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, feats)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written cache file


def producer(videos, every, batch, q, use_hw=False, cache_dir=None):
    """Feed the queue, newest video first; overlaps with GPU work.

    Items: ("cached", vi, feats) | ("frames", vi, start, array) | ("done", vi, complete).
    Always ends with None so the consumer never waits forever.
    """
    try:
        for vi, v in enumerate(videos):
            if cache_dir is not None:
                feats = load_cache(cache_file(cache_dir, v, every))
                if feats is not None:
                    q.put(("cached", vi, feats))
                    continue
            complete = False
            for hw in ((True, False) if use_hw else (False,)):  # --hw: try hardware, fall back to software
                got = False
                try:
                    for start, arr in decode(v, every, batch, hw):
                        got = True
                        q.put(("frames", vi, start, arr))
                    complete = True
                    break
                except Exception as e:
                    if got:  # partial scan: frames already queued, don't rescan
                        print(f"\nwarning: {v.name}: scanned only part of the video ({e})", file=sys.stderr)
                        break
                    if not hw:
                        print(f"\nskip (cannot decode): {v.name}: {e}", file=sys.stderr)
            q.put(("done", vi, complete))
    except Exception as e:
        print(f"\ndecoder thread failed: {e}", file=sys.stderr)
    finally:
        q.put(None)


class Live:
    """While the scan runs: keep the best `want` moments found so far and export each one as soon as it enters the
    list (a worker thread does the ffmpeg work); remove it again if a better moment pushes it out.
    The final ranking in main() reconciles the files, so this only has to be good, not exact."""

    def __init__(self, want, min_gap, floor, make, drop):
        self.want, self.gap, self.floor = want, min_gap, floor
        self.make, self.drop = make, drop
        self.items = []                              # {"s", "vi", "t", "dead", "res"}
        self.q = queue.Queue()
        threading.Thread(target=self._work, daemon=True).start()

    def low(self):
        """Frames scoring below this cannot enter the list."""
        return self.floor if len(self.items) < self.want else max(self.floor, min(i["s"] for i in self.items))

    def offer(self, vi, cands):
        for s, t in sorted(cands, reverse=True):
            near = [i for i in self.items if i["vi"] == vi and abs(i["t"] - t) < self.gap]
            if any(i["s"] >= s for i in near):
                continue
            if not near and len(self.items) >= self.want and s <= min(i["s"] for i in self.items):
                continue
            for i in near:
                self._evict(i)
            item = {"s": s, "vi": vi, "t": t, "dead": False, "res": None}
            self.items.append(item)
            self.q.put(("add", item))
            while len(self.items) > self.want:
                self._evict(min(self.items, key=lambda i: i["s"]))

    def _evict(self, item):
        item["dead"] = True
        self.items.remove(item)
        self.q.put(("del", item))

    def _work(self):
        while True:
            kind, item = self.q.get()
            try:
                if kind == "add" and not item["dead"]:      # evicted before its turn: nothing was written
                    item["res"] = self.make(item["s"], item["vi"], item["t"])
                elif kind == "del" and item["res"]:
                    self.drop(item["res"])
            except Exception as e:  # noqa: BLE001 - a failed preview must never stop the search
                print(f"live preview failed: {type(e).__name__}: {e}", file=sys.stderr)
            finally:
                self.q.task_done()

    def finish(self):
        """Wait for the export queue; -> {(video, t): result} of the moments that are on disk."""
        self.q.join()
        return {(i["vi"], i["t"]): i["res"] for i in self.items if i["res"]}


def speech_filter(cands, videos, args, cache_dir, want, on_keep=None):
    """AND condition: keep candidate frames (best picture score first) whose words were said near that moment.

    Videos are transcribed one at a time, only when a candidate needs them, and the loop stops as soon as `want`
    frames passed, so far fewer videos are transcribed than scanned. -> (hits, {(video index, t): match}).
    """
    import findspeech as fsp                         # only needed for --say; pulls in the speech code
    terms = fsp.parse_query(args.say)
    if not terms:
        sys.exit("--say needs at least one word")
    langs = None if args.say_lang.strip().lower() == "auto" else [x.strip().lower() for x in args.say_lang.split(",") if x.strip()]
    lang_arg = ",".join(langs) if langs else "auto"
    store = fsp.Store(":memory:" if cache_dir is None else cache_dir / "speech.db")
    holder = {}

    def transcriber():
        if "t" not in holder:
            emit("stage", name="loading model")
            try:
                holder["t"] = fsp.Transcriber(args.say_model, langs, args.say_vocab, min(8, os.cpu_count() or 4),
                                              args.say_beam, "batch", args.say_device)
            except Exception as e:  # noqa: BLE001 - nothing can be transcribed without the model
                sys.exit(f"Could not load the Whisper model '{args.say_model}': {type(e).__name__}: {e}")
            emit("stage", name="checking speech")
        return holder["t"]

    emit("stage", name="checking speech")
    keys, kept, said, transcribed, checked = {}, [], {}, 0, 0
    for n, (score, vi, t) in enumerate(cands, 1):
        v = videos[vi]
        checked = n
        emit("progress", index=n, total=len(cands), video=v.name)
        if not common.EVENTS:
            print(f"\r[{n}/{len(cands)}] {v.name}   ", end="", file=sys.stderr)
        if vi not in keys:                           # first candidate in this video: make sure it is transcribed
            keys[vi] = fsp.video_key(v, args.say_model, lang_arg, args.say_vocab)
            if args.say_index != "off" and keys[vi] not in store.done_keys([keys[vi]]):
                try:
                    fsp.transcribe_one(store, keys[vi], v, transcriber, args.say_model)
                    transcribed += 1
                except Exception as e:  # noqa: BLE001 - one bad file must not stop the run
                    print(f"\nfailed to transcribe {v.name}: {type(e).__name__}: {e}", file=sys.stderr)
        m = fsp.match_near(store, keys[vi], terms, t, args.say_window, args.say_match == "fuzzy",
                           args.say_similarity, args.say_all)
        if m:
            kept.append((score, vi, t))
            said[(vi, t)] = m
            if on_keep:
                on_keep(len(kept), (score, vi, t), m)    # show it right away
            if len(kept) >= want:
                break
    if not common.EVENTS:
        print(file=sys.stderr)
    print(f"speech filter: {len(kept)} of {checked} candidate frame(s) matched, {transcribed} video(s) transcribed",
          file=sys.stderr)
    emit("summary", checked=checked, candidates=len(cands), matched=len(kept), transcribed=transcribed)
    return kept, said


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", help="text prompt describing the moment")
    ap.add_argument("folder", type=Path, help="folder with videos")
    ap.add_argument("-n", "--num", type=int, default=None,
                    help="number of best results to return")
    ap.add_argument("-o", "--out", type=Path, default=Path("found"), help="output folder (default: ./found)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="return all moments with cosine similarity >= this (typically 0.22-0.30; "
                         "uncalibrated, -n is more reliable). Default: top 20 if neither -n nor --threshold given")
    ap.add_argument("--max", type=int, default=50,
                    help="cap on results when using --threshold (default: 50)")
    ap.add_argument("-d", "--date", type=parse_dates, metavar="DATES",
                    help="only videos from these dates (file modification date, inclusive): "
                         "2026-12-18, 2026-12-01..2026-12-18, 2026-12-01.. or ..2026-12-18")
    ap.add_argument("-t", "--time", type=parse_range, metavar="HH:MM-HH:MM",
                    help="only videos whose time of day (file modification time) is in this range, "
                         "every day, e.g. 09:00-23:00; a range like 22:00-02:00 wraps past midnight")
    rate = ap.add_mutually_exclusive_group()
    rate.add_argument("--every", type=float, default=1.0, help="sample one frame every N seconds (default: 1)")
    rate.add_argument("-r", "--rate", type=float, default=None,
                      help="sampling rate in frames per second, e.g. 2 or 0.5 (alternative to --every)")
    ap.add_argument("--pad", type=float, default=3.0, help="seconds of video before and after the match (default: 3)")
    ap.add_argument("--min-gap", type=float, default=5.0,
                    help="min seconds between results from the same video (default: 5)")
    ap.add_argument("--no-cache", action="store_true",
                    help="ignore the embedding cache: recompute everything and don't write the cache")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE,
                    help=f"embedding cache folder (default: {DEFAULT_CACHE})")
    ap.add_argument("--hw", action="store_true",
                    help="use the VideoToolbox hardware decoder (faster on high-bitrate 4K, slower on small low-bitrate clips)")
    ap.add_argument("--run-dir", type=Path, default=None,
                    help="save this run's results exactly here (default: <out>/<date-time>_<prompt>)")
    ap.add_argument("--events", action="store_true",
                    help="print progress and results as JSON lines on stdout (for the GUI)")
    ap.add_argument("-b", "--batch", type=int, default=64)
    sg = ap.add_argument_group("speech filter (AND condition)",
                               "Keep only frames where the given words are also SAID near that moment. "
                               "Speech is transcribed only for the videos that have candidate frames.")
    sg.add_argument("--say", default="", metavar="WORDS",
                    help='words or phrases, comma separated, e.g. "milk, dinner is ready"; a frame is kept only if '
                         "they are said within --say-window seconds of it")
    sg.add_argument("--say-window", type=float, default=5.0, help="seconds before and after the frame (default 5)")
    sg.add_argument("--say-all", action="store_true", help="require every comma-separated term, not just one")
    sg.add_argument("--candidates", type=int, default=200,
                    help="how many of the best picture matches to check for speech (default 200); "
                         "raise it if too few frames pass")
    sg.add_argument("--say-lang", default="auto", help="spoken language: auto, a code (ru), or a list (ru,en)")
    sg.add_argument("--say-model", default="small", help="Whisper model: tiny, base, small (default), medium, ...")
    sg.add_argument("--say-vocab", default="", help="names or unusual words to help recognition")
    sg.add_argument("--say-match", choices=["fuzzy", "exact"], default="fuzzy",
                    help="fuzzy tolerates recognition errors (default)")
    sg.add_argument("--say-similarity", type=float, default=0.8, help="minimum spelling similarity for fuzzy (0.8)")
    sg.add_argument("--say-index", choices=["auto", "off"], default="auto",
                    help="auto: transcribe candidate videos that are not transcribed yet (default); "
                         "off: use only transcripts that already exist")
    sg.add_argument("--say-beam", type=int, default=5, help="Whisper beam size (5 default; 1 = faster, less exact)")
    sg.add_argument("--say-device", choices=["cpu", "mps"], default="cpu", help="cpu, or mps = Apple GPU (about 10x faster)")
    args = ap.parse_args()
    common.EVENTS = args.events
    if args.rate is not None:
        if args.rate <= 0:
            ap.error("--rate must be > 0")
        args.every = 1.0 / args.rate
    elif args.every <= 0:
        ap.error("--every must be > 0")

    if args.say.strip() and args.candidates < 1:
        ap.error("--candidates must be at least 1")
    videos = find_videos(args.folder, args.out, args.date, args.time)

    slug = re.sub(r"[^\w]+", "-", args.text.lower()).strip("-")[:40] or "query"
    run_dir = args.run_dir or args.out / f"{datetime.now():%Y%m%d-%H%M%S}_{slug}"
    emit("start", videos=len(videos), run_dir=str(run_dir.resolve()))
    emit("stage", name="loading model")
    model = CLIPModel.from_pretrained(MODEL, torch_dtype=DTYPE).to(DEVICE).eval()
    proc = CLIPProcessor.from_pretrained(MODEL)
    mean, std = MEAN.to(DEVICE, DTYPE), STD.to(DEVICE, DTYPE)

    cache_dir = None if args.no_cache else args.cache_dir
    q = queue.Queue(maxsize=4)
    threading.Thread(target=producer, args=(videos, args.every, args.batch, q, args.hw, cache_dir), daemon=True).start()

    hits = []  # (score, video index, time)
    if args.num is not None:
        want = args.num
    elif args.threshold is not None:
        want = args.max
    else:
        want = 20
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {"prompt": args.text, "folder": str(args.folder.resolve())}
    if args.say.strip():
        meta["say"] = args.say
    (run_dir / "run.json").write_text(json.dumps(meta))

    def export_hit(rank, s, vi, t, m=None, announce=True):
        """Save the frame and the clip of one moment -> its result dict, or None if ffmpeg failed."""
        v = videos[vi]
        when = datetime.fromtimestamp(recording_start(v) + t)
        base = f"{rank:02d}_{s:.3f}_{when:%Y-%m-%d_%H-%M-%S}_{v.stem}"
        try:
            save_frame(v, t, run_dir / f"{base}.jpg")
            cut_clip(v, t, args.pad, run_dir / f"{base}.mp4")
        except subprocess.CalledProcessError:
            for ext in (".jpg", ".mp4"):  # drop half-written files
                (run_dir / f"{base}{ext}").unlink(missing_ok=True)
            print(f"failed to export {v.name} @ {stamp(t)}, skipped", file=sys.stderr)
            return None
        res = dict(rank=rank, score=round(s, 4), when=f"{when:%Y-%m-%d %H:%M:%S}", video=str(v),
                   offset=round(t, 1), jpg=f"{base}.jpg", mp4=f"{base}.mp4")
        if m:
            res.update(snippet=m["snippet"], marks=m["marks"])
        if announce:
            if common.EVENTS:
                emit("result", **res)
            else:
                print(f"{s:.3f}  {when:%Y-%m-%d %H:%M:%S}  {v}  @ {stamp(t)}" + (f'  "{m["snippet"]}"' if m else ""))
        return res

    def drop_result(res):
        for k in ("jpg", "mp4"):
            (run_dir / res[k]).unlink(missing_ok=True)
        emit("unresult", jpg=res["jpg"])

    live = None
    if common.EVENTS and not args.say.strip():       # picture only: moments appear on the page while the scan runs
        live = Live(want, args.min_gap, args.threshold if args.threshold is not None else -1e9,
                    lambda s, vi, t: export_hit(0, s, vi, t), drop_result)
    emit("stage", name="scanning")
    with torch.no_grad():
        if len(proc.tokenizer(args.text)["input_ids"]) > 77:
            print("warning: prompt is longer than 77 tokens, the end will be ignored", file=sys.stderr)
        t_in = proc(text=[args.text], return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        qv = torch.nn.functional.normalize(model.get_text_features(**t_in), dim=-1)[0]
        pending = {}  # vi -> embeddings computed so far, saved to the cache when the video is complete
        reused = computed = 0
        while (item := q.get()) is not None:
            kind, vi = item[0], item[1]
            if kind == "done":
                parts = pending.pop(vi, [])
                if item[2] and parts and cache_dir is not None:
                    try:
                        save_cache(cache_file(cache_dir, videos[vi], args.every), np.concatenate(parts))
                    except OSError as e:
                        print(f"\nwarning: cannot write cache: {e}", file=sys.stderr)
                computed += 1
                continue
            if kind == "cached":
                f, start = torch.from_numpy(item[2]).to(DEVICE, DTYPE), 0
                reused += 1
            else:
                start, arr = item[2], item[3]
                x = torch.from_numpy(arr).to(DEVICE).permute(0, 3, 1, 2).to(DTYPE).div_(255)
                f = torch.nn.functional.normalize(model.get_image_features(pixel_values=(x - mean) / std), dim=-1)
                if cache_dir is not None:
                    pending.setdefault(vi, []).append(f.cpu().numpy())
            scores = (f @ qv).float().cpu().tolist()
            for k, s in enumerate(scores):
                hits.append((s, vi, (start + k) * args.every))
            if live:
                lo = live.low()
                live.offer(vi, [(s, (start + k) * args.every) for k, s in enumerate(scores) if s >= lo])
            if common.EVENTS:
                emit("progress", index=vi + 1, total=len(videos), video=videos[vi].name)
            else:
                print(f"\r[{vi + 1}/{len(videos)}] {videos[vi].name}  {stamp(hits[-1][2])}   ", end="", file=sys.stderr)
        print(file=sys.stderr)
        if cache_dir is not None:
            print(f"cache: {reused} video(s) reused, {computed} computed", file=sys.stderr)
            emit("cache", reused=reused, computed=computed)

    # best first; dedupe stops as soon as enough distinct moments are kept (a hit can only be suppressed by a better one)
    if args.num is None and args.threshold is not None:
        hits = [h for h in hits if h[0] >= args.threshold]
    said, shown = {}, {}                             # said: (video, t) -> speech match; shown: already exported live                                        # (video index, time) -> speech match, for --say
    if args.say.strip():
        hits = dedupe(hits, args.min_gap, limit=max(args.candidates, want))
        def show(rank, h, m):
            res = export_hit(rank, h[0], h[1], h[2], m)
            if res:
                shown[(h[1], h[2])] = res
        hits, said = speech_filter(hits, videos, args, cache_dir, want, on_keep=show)
    else:
        hits = dedupe(hits, args.min_gap, limit=want)
    hits.sort(key=lambda h: -h[0])

    emit("stage", name="exporting")
    on_disk = live.finish() if live else dict(shown)   # moments already written while searching
    saved, results = 0, []
    for rank, (s, vi, t) in enumerate(hits, 1):
        emit("export", done=rank - 1, total=len(hits))
        res = on_disk.pop((vi, t), None)
        if res and res["rank"] != rank:                # a live preview: take its final place in the ranking
            old = res
            res = dict(res, rank=rank, jpg=old["jpg"].replace(f"{old['rank']:02d}_", f"{rank:02d}_", 1),
                       mp4=old["mp4"].replace(f"{old['rank']:02d}_", f"{rank:02d}_", 1))
            for k in ("jpg", "mp4"):
                os.replace(run_dir / old[k], run_dir / res[k])
        elif not res:
            res = export_hit(rank, s, vi, t, said.get((vi, t)), announce=live is None)
        if res:
            saved += 1
            results.append(res)
    for res in on_disk.values():                       # previews that did not make the final list
        drop_result(res)
    emit("results", items=results)                     # the page replaces what it showed with this final list
    if args.say.strip():
        (run_dir / "results.json").write_text(json.dumps(results))
    print(f"{saved}/{len(hits)} moment(s) saved to {run_dir}", file=sys.stderr)
    emit("done", saved=saved, total=len(hits), run_dir=str(run_dir.resolve()))


if __name__ == "__main__":
    main()
