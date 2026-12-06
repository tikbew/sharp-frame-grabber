# sharp-frame-grabber

A small, single-file Python script (`extract_frames.py`) that pulls **clean, non-repeating still frames** out of a video,
for building image datasets (for example, training an image classifier on your own footage).

> **How this was made:** the code and this README were written by Claude (Anthropic), using Claude Code.
> david furchak reviewed and tested it and maintains this repo.

## What it does

For each video, it:

1. **Samples** a fixed number of frames per second of video (default: 1), instead of every frame.
2. **Skips small frames** below a minimum width/height (default: 300 x 300).
3. **Skips blurry frames**, using the variance of the Laplacian as a sharpness score.
4. **Skips near-copies**, i.e. frames that look almost the same as the last frame it saved
   (useful when the camera holds still).

It then saves the kept frames as JPEGs named `<video>_<number>_t<seconds>s.jpg`, so every frame
shows where in the video it came from. Numbering continues from the files already in the folder,
so running it on several videos into one folder never overwrites anything. At the end it prints
how many frames were kept and how many were skipped for each reason.

## Install

Python 3.8+.

```
pip install -r requirements.txt
```

## Use

```
# One frame per second into ./frames
python extract_frames.py --video clip.mp4 --output frames

# Two frames per second into ./dataset/cats (handy for one folder per class)
python extract_frames.py --video clip.mp4 --output dataset --label cats --fps 2

# See what would be kept, without writing anything
python extract_frames.py --video clip.mp4 --output frames --dry-run
```

| Option | Default | Meaning |
|---|---|---|
| `--video` | (required) | Video file to read |
| `--output` | `frames` | Output folder |
| `--label` | none | Optional sub-folder inside `--output` |
| `--fps` | 1.0 | Frames sampled per second of video |
| `--blur-threshold` | 50 | Lower keeps more (possibly blurry) frames |
| `--similarity-threshold` | 8 | Lower keeps more (possibly repetitive) frames |
| `--min-width`, `--min-height` | 300 | Skip frames smaller than this |
| `--dry-run` | off | Print the counts, write nothing |

**Tuning tip:** run with `--dry-run` first. If too few frames are kept, lower `--blur-threshold`
or `--similarity-threshold`. The right blur value depends on the footage (resolution, lighting,
how busy the scene is).

## How it compares

It is deliberately small and readable. Other tools may suit you better:

- **ffmpeg** can sample frames (`-vf fps=1`) and drop near-duplicates (`mpdecimate`), and it is fast,
  but it has no blur filter and the commands are hard to read.
- **PySceneDetect** and **Katna** find scene changes or "key" frames; they are built for video
  editing and summaries rather than for dataset building.

What this script adds is all four dataset filters (rate, size, blur, near-copy) in one ~200-line
file you can read and change, with a count of what it kept and skipped.

**Limits:** the near-copy check compares each frame only with the *last saved* frame, not with all
saved frames, so a scene that returns later will be saved again. The thresholds are simple and
footage-dependent.

## Your videos

Only use videos you have the right to use. This repo contains no sample footage or frames.

## Licence

MIT; see [LICENSE](LICENSE).
