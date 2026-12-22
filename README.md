# FindMoment

**Context search for big video libraries, for free.** Describe a moment in plain English, or search for words
that were said, or both, and get the exact frames and clips. It runs on your own computer with small open
models: no cloud service, no API key, no per-minute or per-query fees, and nothing is uploaded.

```
findmoment.py "a person standing in the kitchen" ~/Videos --date 2026-10-29 --time 06:00-09:00 -n 10
```

FindMoment samples frames from your videos, scores them against your text with
[CLIP](https://github.com/openai/CLIP), and saves the best matches as **a frame (`.jpg`) plus a short
video clip (`.mp4`)**, named with the real recording date and time. It runs entirely on your machine: no
video, frame or prompt ever leaves your computer (the CLIP model is downloaded once from Hugging Face).

## The goal

Finding one moment in tens of thousands of hours of footage should not need an expensive video-understanding
model or a subscription. FindMoment gets there with cheap, local building blocks and by never doing the same
work twice:

- **Pictures:** one small CLIP model turns sampled frames into vectors. Each video is embedded once and cached,
  so the first scan of a library is the slow one and every later search over it takes seconds.
- **Speech:** Whisper transcribes a video once and stores the words in a local database, so later searches are instant.
- **Both together:** the cheap picture search narrows millions of frames to a few hundred candidates, and the
  slower speech recognition runs only on the videos that contain a candidate. That keeps the combination
  affordable on a laptop.
- **Built for big folders:** it was made for security-camera libraries (tens of thousands of one-minute files),
  searches the newest videos first, and shows results while it is still searching.

![FindMoment web GUI: filters, live runs and history, results grid with previews](docs/screenshot.png)
*The web GUI: filters, live runs and history, and a results grid with previews.*

## Features

- **Semantic text search** over video frames (CLIP ViT-B/32), e.g. "a red car", "someone opening the fridge", "snowy street at night".
- **Frame + video fragment** saved for every match, with the recording time in the file name.
- **Filters:** date range, time of day (every day, wraps past midnight), sampling rate.
- **Fast:** ffmpeg decodes and downsizes frames in a background thread while the GPU embeds them (Apple Silicon / CUDA / CPU), in fp16.
- **Embedding cache:** repeat searches over the same videos are near-instant. `--no-cache` to start fresh.
- **Newest first:** videos are searched from the most recent to the oldest.
- **Speech search** (`findspeech.py`): find the moment someone said a word or phrase, using Whisper. Works in many languages, same filters and same frame + clip output. See below.
- **Picture AND speech** (`findmoment.py --say`): find frames that match a description *and* where given words are spoken at that moment.
- **Live results:** matches appear in the GUI (and as events for scripts) while the search is still running, and are re-ranked as better ones are found. When it ends, the results are sorted by date.
- **Local web GUI:** start several searches at once, watch progress and status of each, preview results, keep a history.
- **Free and private:** open models on your own machine, no account, no API key, no uploads.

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

## Search by speech

```
findspeech.py "good morning, milk" ~/Videos -d 2026-10-20..2026-10-29 -t 06:00-09:00 --lang en -n 10
findspeech.py "молоко" ~/Videos --lang ru,en --all --window 20
findspeech.py "" ~/Videos --index only        # only transcribe (build the index), no search
```

Audio is transcribed with [Whisper](https://github.com/SYSTRAN/faster-whisper) (word timestamps) and the
transcripts are stored in `~/.cache/findmoment/speech.db`, so each video is transcribed once and later
searches over it are instant (`--index off` searches only what is already transcribed). Clips with no audible
sound are skipped without running the model. Words are matched tolerantly (`--match exact` for exact words),
commas separate terms, `--all` requires every term within `--window` seconds. Saved moments contain the frame at
the spoken word and a clip around it, plus the recognised sentence in `results.json`. Same `-d`, `-t`, `-n`,
`--pad`, `--min-gap`, `--no-cache` as `findmoment.py`.

### Picture AND speech

Use speech as an extra condition on a picture search: first the best picture matches are found, then only the
frames where your words were also said near that moment are kept.

```
findmoment.py "a woman in the kitchen" ~/Videos --say "dinner, milk" --say-window 5 --say-lang ru -n 10
```

- A frame is kept if a word or phrase from `--say` was said within `--say-window` seconds (default 5) before or
  after it. `--say-all` requires every comma-separated term.
- The best `--candidates` picture matches (default 200) are checked, best first, and the check stops as soon as
  `-n` frames pass. Speech is transcribed **only for videos that contain a candidate frame**, one at a time, so
  far fewer videos are transcribed than scanned. Raise `--candidates` if too few frames pass.
- Results are ranked by picture score and show the recognised sentence with the matched words highlighted.
- Other options: `--say-lang`, `--say-model`, `--say-vocab`, `--say-match exact`, `--say-index off` (use only
  transcripts that already exist), `--say-beam 1` and `--say-device mps` (faster, see Speed below).
- Frames that pass the speech check appear in the GUI one by one. Candidates are checked best-first, so the
  slow part (transcribing) is spent only where the picture already matches.
- In the web GUI, type the words in **And these words were said** (under the description, with its own language field) in By picture mode; the speech settings appear.

### How speech search works

1. **Audio.** ffmpeg decodes each video's audio to 16 kHz mono. A loudness check skips clips with no audible
   sound (in security footage most clips are silent), so the model only runs where something could be said.
2. **Transcription.** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Whisper, int8 on the CPU)
   transcribes with voice-activity detection and records every word with its start and end time and a
   confidence. Very short isolated words that voice-activity detection tends to miss are recovered by a
   second pass over loud stretches, with stricter confidence limits. Segments that look like noise or typical
   Whisper inventions ("Thank you for watching") are dropped.
3. **Index.** Words and timestamps are stored in a local SQLite database (`speech.db`), keyed by file path,
   size, modification time, model and language, so a changed file or a different model is transcribed afresh.
   Progress is saved per video, so a cancelled run resumes where it stopped.
4. **Search.** Your terms are normalised (case, accents, punctuation, Hebrew final letters) and matched
   against the stored words, with fuzzy spelling matching unless `--match exact`. A phrase must be said as
   consecutive words. The score is the word confidence times the match similarity.
5. **Export.** The frame is taken at the spoken word and a clip (`--pad` seconds each side) is cut around it,
   using the same code as the picture search. The recognised sentence is saved with the result.

Everything runs locally. Whisper models are downloaded once from Hugging Face on first use
(`small` is about 460 MB).

**Languages.** Whisper is multilingual (English, Russian, Hebrew and about 100 others). It picks one language
per clip, so a clip that mixes languages is transcribed mostly in one of them. Accuracy is best for English
and Russian and weaker for Hebrew and noisy audio.

**Limits.** Recognition on quiet 8 kHz camera audio makes mistakes, so expect some misses and some wrong hits;
fuzzy matching and `--vocab "names, unusual words"` help. Search results are only as good as the transcripts.

Notes: type the words in the language that is spoken; naming it with `--lang` is faster and more accurate;
`--model` trades speed for accuracy (`small` is the default; Hebrew and noisy audio benefit from larger models).
### Speed

Transcribing is the slow part: expect minutes per hour of footage that contains real sound, and much more in
daytime hours with a lot of noise. Measured on 13 sound-bearing daytime clips (`small` model, Apple M1):

| Setting | Time per clip | Notes |
|---|---|---|
| default (`--beam 5 --recovery batch`) | about 2/3 of the old pace | keeps 95% of the confident words of the previous setup |
| `--beam 1` (greedy) | about 3.5x faster than the old pace | changes roughly half of the words on noisy audio |
| `--device mps` (Apple GPU) | about 10x faster, CPU stays free | experimental; float16, different words than the CPU |
| `--recovery off` | fastest, but may miss isolated short words | |

Accuracy is not simply better or worse between these modes: on clean synthetic speech they all recover 46 to 48
of 48 spoken test words, but on real noisy audio the transcripts differ, and without reference transcripts
of your footage I cannot say which is closer to the truth. Transcripts from different modes share one cache.
Other levers: a smaller `--model` (`base`, `tiny`), a narrower `-d` / `-t` window, and `--index only` to prepare
transcripts ahead of time.

## Web GUI

```bash
.venv/bin/python gui/server.py --open      # http://127.0.0.1:8765
```

Standard library only, listens on `127.0.0.1` only. Every search is its own process, so you can run several
at once. You get a filter form with a folder browser, live progress and status per run, image previews with
clip playback, **live results** that show up while a search is still running (newest find first, then sorted by date, newest first by default; you can also sort oldest first or by best match), green frames on results you already opened, a **Restart** button, a **By picture / By speech** switch (speech adds language, model, matching and transcript options, and highlights the recognised words; an optional **And these words were said** filter combines both), and a history of earlier runs (including result folders made from the command line) that you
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
