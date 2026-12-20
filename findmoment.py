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
import shutil
import subprocess
import sys
import tempfile
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

MODEL = "openai/clip-vit-base-patch32"
SIZE = 224
CACHE_VERSION = "v1"  # bump when frame sampling/cropping changes, to invalidate old caches
DEFAULT_CACHE = Path.home() / ".cache" / "findmoment"
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv", ".flv"}
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE != "cpu" else torch.float32
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


EVENTS = False  # --events: print machine-readable JSON lines on stdout (used by the GUI)


def emit(event, **data):
    if EVENTS:
        print(json.dumps({"event": event, **data}), flush=True)


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def stamp(t):
    m, s = divmod(int(t), 60)
    h, m = divmod(m, 60)
    return f"{h:d}h{m:02d}m{s:02d}s" if h else f"{m:02d}m{s:02d}s"


def video_duration(path):
    """Clip length in seconds from ffmpeg's header dump, or None."""
    out = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                         capture_output=True, text=True).stderr
    m = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", out)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else None


def recording_start(path):
    """Unix time the clip started recording.

    1) a 10-digit unix timestamp in the file name (e.g. Mijia 12M55S_1793247175.mp4);
    2) otherwise file modification time minus clip duration (mtime is when recording ended).
    """
    for num in re.findall(r"(?<!\d)\d{10}(?!\d)", path.stem):
        if 1.3e9 <= int(num) <= 2.2e9:
            return float(num)
    return path.stat().st_mtime - (video_duration(path) or 0.0)


def parse_range(text):
    try:
        a, b = text.split("-")
        t = [datetime.strptime(x.strip(), "%H:%M").time() for x in (a, b)]
    except ValueError:
        raise argparse.ArgumentTypeError("expected HH:MM-HH:MM, e.g. 09:00-23:00")
    return t[0], t[1]


def parse_dates(text):
    """'2026-12-01..2026-12-18', '2026-12-01..', '..2026-12-18' or a single day."""
    try:
        a, sep, b = text.partition("..")
        parse = lambda x: datetime.strptime(x.strip(), "%Y-%m-%d").date() if x.strip() else None
        lo, hi = parse(a), (parse(b) if sep else parse(a))
    except ValueError:
        raise argparse.ArgumentTypeError("expected YYYY-MM-DD, FROM..TO, FROM.. or ..TO")
    if lo is None and hi is None:
        raise argparse.ArgumentTypeError("expected YYYY-MM-DD, FROM..TO, FROM.. or ..TO")
    return lo, hi


def in_dates(ts, rng):
    lo, hi = rng
    d = datetime.fromtimestamp(ts).date()
    return (lo is None or d >= lo) and (hi is None or d <= hi)


def in_range(ts, rng):
    start, end = rng
    t = datetime.fromtimestamp(ts).time()
    return start <= t <= end if start <= end else t >= start or t <= end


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


def dedupe(hits, min_gap):
    """hits: list of (score, video, t). Keep best per neighbourhood within a video."""
    kept = []
    for h in sorted(hits, key=lambda x: -x[0]):
        if all(h[1] != k[1] or abs(h[2] - k[2]) >= min_gap for k in kept):
            kept.append(h)
    return kept


def cut_clip(src, t, pad, dst):
    start = max(0.0, t - pad)
    subprocess.run(
        [ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", str(src),
         "-t", f"{2 * pad:.2f}", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-movflags", "+faststart", str(dst)],
        check=True)


def save_frame(src, t, dst):
    subprocess.run(
        [ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(src),
         "-frames:v", "1", "-q:v", "2", str(dst)],
        check=True)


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
    args = ap.parse_args()
    global EVENTS
    EVENTS = args.events
    if args.rate is not None:
        if args.rate <= 0:
            ap.error("--rate must be > 0")
        args.every = 1.0 / args.rate
    elif args.every <= 0:
        ap.error("--every must be > 0")

    out_root = args.out.resolve()
    videos = [p for p in args.folder.rglob("*")
              if p.suffix.lower() in VIDEO_EXTS and not p.name.startswith(".") and p.is_file()
              and out_root not in p.resolve().parents]  # never re-scan our own output clips
    if not videos:
        sys.exit(f"No videos found in {args.folder}")
    if args.date:
        videos = [p for p in videos if in_dates(p.stat().st_mtime, args.date)]
        if not videos:
            sys.exit("No videos in the given date range")
    if args.time:
        videos = [p for p in videos if in_range(p.stat().st_mtime, args.time)]
        if not videos:
            sys.exit(f"No videos with time of day in {args.time[0]:%H:%M}-{args.time[1]:%H:%M}")
    videos.sort(key=lambda p: p.stat().st_mtime, reverse=True)  # newest first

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
            for k, s in enumerate((f @ qv).float().cpu().tolist()):
                hits.append((s, vi, (start + k) * args.every))
            if EVENTS:
                emit("progress", index=vi + 1, total=len(videos), video=videos[vi].name)
            else:
                print(f"\r[{vi + 1}/{len(videos)}] {videos[vi].name}  {stamp(hits[-1][2])}   ", end="", file=sys.stderr)
        print(file=sys.stderr)
        if cache_dir is not None:
            print(f"cache: {reused} video(s) reused, {computed} computed", file=sys.stderr)
            emit("cache", reused=reused, computed=computed)

    hits = dedupe(hits, args.min_gap)
    hits.sort(key=lambda h: -h[0])
    if args.num is not None:
        hits = hits[:args.num]
    elif args.threshold is not None:
        hits = [h for h in hits if h[0] >= args.threshold][:args.max]
    else:
        hits = hits[:20]

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps({"prompt": args.text, "folder": str(args.folder.resolve())}))
    emit("stage", name="exporting")
    saved = 0
    for rank, (s, vi, t) in enumerate(hits, 1):
        v = videos[vi]
        when = datetime.fromtimestamp(recording_start(v) + t)
        base = f"{rank:02d}_{s:.3f}_{when:%Y-%m-%d_%H-%M-%S}_{v.stem}"
        emit("export", done=rank - 1, total=len(hits))
        try:
            save_frame(v, t, run_dir / f"{base}.jpg")
            cut_clip(v, t, args.pad, run_dir / f"{base}.mp4")
            saved += 1
            if EVENTS:
                emit("result", rank=rank, score=round(s, 4), when=f"{when:%Y-%m-%d %H:%M:%S}", video=str(v),
                     offset=round(t, 1), jpg=f"{base}.jpg", mp4=f"{base}.mp4")
            else:
                print(f"{s:.3f}  {when:%Y-%m-%d %H:%M:%S}  {v}  @ {stamp(t)}")
        except subprocess.CalledProcessError:
            for ext in (".jpg", ".mp4"):  # drop half-written files
                (run_dir / f"{base}{ext}").unlink(missing_ok=True)
            print(f"failed to export {v.name} @ {stamp(t)}, skipped", file=sys.stderr)
    print(f"{saved}/{len(hits)} moment(s) saved to {run_dir}", file=sys.stderr)
    emit("done", saved=saved, total=len(hits), run_dir=str(run_dir.resolve()))


if __name__ == "__main__":
    main()
