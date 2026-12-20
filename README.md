# FindMoment

Search your videos by describing a moment in plain English.

```
findmoment.py "a person standing in the kitchen" ~/Videos --date 2026-10-29 --time 06:00-09:00 -n 10
```

FindMoment samples frames from your videos, scores them against your text with
[CLIP](https://github.com/openai/CLIP), and saves the best matches as **a frame (`.jpg`) plus a short
video clip (`.mp4`)**, named with the real recording date and time. It runs entirely on your machine: no
video, frame or prompt ever leaves your computer (the CLIP model is downloaded once from Hugging Face).

It was built for large folders of security-camera clips (tens of thousands of one-minute files), so it
caches embeddings: the first scan of a video is the slow one, every later search over it takes seconds.

![FindMoment web GUI: filters, live runs and history, results grid with previews](docs/screenshot.png)
*The web GUI: filters, live runs and history, and a results grid with previews.*

## Features

- **Semantic text search** over video frames (CLIP ViT-B/32), e.g. "a red car", "someone opening the fridge", "snowy street at night".
- **Frame + video fragment** saved for every match, with the recording time in the file name.
- **Filters:** date range, time of day (every day, wraps past midnight), sampling rate.
- **Fast:** ffmpeg decodes and downsizes frames in a background thread while the GPU embeds them (Apple Silicon / CUDA / CPU), in fp16.
- **Embedding cache:** repeat searches over the same videos are near-instant. `--no-cache` to start fresh.
- **Newest first:** videos are searched from the most recent to the oldest.
- **Local web GUI:** start several searches at once, watch progress and status of each, preview results, keep a history.

## Install

Requires Python 3.9+. ffmpeg is used for decoding and cutting clips; if it is not on your `PATH`, a bundled
copy from `imageio-ffmpeg` is used.

```bash
git clone https://github.com/daogurtsov/FindMoment.git
cd FindMoment
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The first run downloads the CLIP model (about 600 MB).

## Command line

```bash
.venv/bin/python findmoment.py "a dog catching a frisbee" ~/Videos            # 20 best moments
.venv/bin/python findmoment.py "a dog catching a frisbee" ~/Videos -n 10 -o ~/found
.venv/bin/python findmoment.py "a red car" ~/Videos -d 2026-10-20..2026-10-29 -t 08:00-20:00 -r 0.5
.venv/bin/python findmoment.py "a red car" ~/Videos --threshold 0.28 --max 30 # everything above a score
.venv/bin/python findmoment.py "a red car" ~/Videos --no-cache                # ignore the cache
```

Results go to `<out>/<date-time>_<prompt>/` (default `./found`), as
`<rank>_<score>_<recording date>_<recording time>_<video name>.jpg|mp4`.

| Option | Meaning |
|---|---|
| `-n N` | return the N best moments (default 20 if neither `-n` nor `--threshold`) |
| `--threshold S`, `--max M` | return all moments scoring at least `S` (typically 0.22–0.30), at most `M` |
| `-d DATES` | file date: `2026-12-18`, `2026-12-01..2026-12-18`, `2026-12-01..`, `..2026-12-18` |
| `-t HH:MM-HH:MM` | time of day, every day; `22:00-02:00` wraps past midnight |
| `--every N` / `-r R` | sample one frame every N seconds / R frames per second (default: 1 per second) |
| `--pad S` | seconds of video before and after the match in the clip (default 3) |
| `--min-gap S` | minimum seconds between results from the same video (default 5) |
| `--no-cache`, `--cache-dir DIR` | skip the embedding cache / choose where it lives (default `~/.cache/findmoment`) |
| `--hw` | use the macOS VideoToolbox hardware decoder (faster for big high-bitrate video, slower for small clips) |
| `-o DIR`, `--run-dir DIR` | output folder / save this run exactly here |

Dates and times come from the file's modification time. The recording time in result names comes from a
10-digit unix timestamp in the file name when there is one (for example `12M55S_1793247175.mp4`), otherwise
from modification time minus clip duration.

## Web GUI

```bash
.venv/bin/python gui/server.py --open      # http://127.0.0.1:8765
```

Standard library only, listens on `127.0.0.1` only. Every search is its own process, so you can run several
at once. You get a filter form with a folder browser, live progress and status per run, image previews with
clip playback, and a history of earlier runs (including result folders made from the command line) that you
can clear, with or without deleting the files.

## How well does it work?

Good at: objects, scenes, colors, weather, people and broad activities that are large in frame
("a person in the kitchen", "a red car", "snow"). Weaker at: small or distant objects, counting, left/right
relations, negation, reading text, and recognising specific people. It scores single frames, so it cannot
see motion or hear sound.

Things to know:

- Frames are resized and center-cropped to a square, so objects at the far left/right edge of wide video can be missed.
- The score threshold is not calibrated between prompts. `-n` (best N) is more reliable than `--threshold`.
- Events shorter than the sampling interval can be missed. Use `-r 2` for brief events.
- Prompts work best as short English photo descriptions.

## Development notes

- `findmoment.py` is a single file. `--events` prints machine-readable JSON lines (used by the GUI).
- Bump `CACHE_VERSION` in `findmoment.py` if you change how frames are sampled or cropped.
- No test suite yet; contributions welcome.

## License

[MIT](LICENSE). CLIP weights are released by OpenAI under the MIT license; this project downloads them
through Hugging Face `transformers`.
