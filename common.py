"""Helpers shared by findmoment.py (search by picture) and findspeech.py (search by speech).

Video discovery and date/time filters, recording-time detection, frame and clip export with ffmpeg,
and the JSON progress events the GUI reads. Nothing here needs torch or any model.
"""
import argparse
import bisect
import json
import threading
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv", ".flv"}
DEFAULT_CACHE = Path.home() / ".cache" / "findmoment"
EVENTS = False  # set True by --events: print machine-readable JSON lines on stdout (used by the GUI)


_EMIT_LOCK = threading.Lock()


def emit(event, **data):
    if EVENTS:
        line = json.dumps({"event": event, **data})
        with _EMIT_LOCK:                      # several threads report (scan, live export): keep lines whole
            print(line, flush=True)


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


def dedupe(hits, min_gap, limit=None):
    """hits: list of (score, video, t, ...). Keep the best hit per neighbourhood within a video, best first.

    A hit is dropped when a better one was kept in the same video less than `min_gap` seconds away. Only the two
    nearest kept times in that video can be that close, so each hit costs a binary search (O(n log n) overall;
    the earlier all-pairs check took hours on a few hundred thousand frames). `limit` stops once that many are kept.
    """
    kept, times = [], {}                        # times[video] = sorted times of the hits kept in it
    for h in sorted(hits, key=lambda x: -x[0]):
        ts = times.setdefault(h[1], [])
        i = bisect.bisect_left(ts, h[2])
        if (i > 0 and h[2] - ts[i - 1] < min_gap) or (i < len(ts) and ts[i] - h[2] < min_gap):
            continue
        ts.insert(i, h[2])
        kept.append(h)
        if limit is not None and len(kept) >= limit:
            break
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


def find_videos(folder, out_dir, date=None, time=None):
    """Videos under `folder`, filtered by file date / time of day, newest first.

    Exits with a readable message when nothing matches. Anything inside the output folder is
    ignored so a run never re-reads its own clips.
    """
    out_root = Path(out_dir).resolve()
    videos = [p for p in Path(folder).rglob("*")
              if p.suffix.lower() in VIDEO_EXTS and not p.name.startswith(".") and p.is_file()
              and out_root not in p.resolve().parents]
    if not videos:
        sys.exit(f"No videos found in {folder}")
    if date:
        videos = [p for p in videos if in_dates(p.stat().st_mtime, date)]
        if not videos:
            sys.exit("No videos in the given date range")
    if time:
        videos = [p for p in videos if in_range(p.stat().st_mtime, time)]
        if not videos:
            sys.exit(f"No videos with time of day in {time[0]:%H:%M}-{time[1]:%H:%M}")
    videos.sort(key=lambda p: p.stat().st_mtime, reverse=True)  # newest first
    return videos
