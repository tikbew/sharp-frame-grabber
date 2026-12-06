"""
extract_frames.py - pull clean, non-repeating still frames out of a video,
for building image datasets (for example, training an image classifier).

Written by Claude (Anthropic) via Claude Code; reviewed and tested by david furchak.
Licence: MIT (see LICENSE).

What it does, in order, for each sampled frame:
  1. Samples at a fixed rate (default 1 frame per second of video), not every frame.
  2. Skips frames smaller than a minimum width/height.
  3. Skips blurry frames (variance of the Laplacian below a threshold).
  4. Skips frames that look almost the same as the last frame it saved.
Saved files are named <video name>_<number>_t<seconds>s.jpg, and numbering continues
from the files already in the output folder, so re-runs never overwrite earlier frames.

Usage:
    python extract_frames.py --video clip.mp4 --output frames
    python extract_frames.py --video clip.mp4 --output dataset --label cats --fps 2
    python extract_frames.py --video clip.mp4 --output frames --dry-run

Version: 1.1.0
Change log:
  1.1.0 (2026-12-01)
    - Free-text --label (optional) replaces the fixed two-class option; without it,
      frames go straight into --output.
    - Frames that are not sampled are skipped without being decoded (faster on long videos).
      The frames kept are the same as in 1.0.0.
    - Correct duration and progress when a video does not report its frame count.
    - New --dry-run: prints what would be saved, writes nothing.
    - New --min-width / --min-height options; input checks on all numbers.
  1.0.0 - original version.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

__version__ = "1.1.0"


def variance_of_laplacian(image):
    """Sharpness score: a low value means a blurry or motion-blurred frame."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def frame_difference(frame_a, frame_b):
    """Rough difference between two frames (0 = identical, higher = more different)."""
    small_a = cv2.resize(frame_a, (64, 64))
    small_b = cv2.resize(frame_b, (64, 64))
    return float(np.mean(cv2.absdiff(small_a, small_b)))


def extract_frames(video_path, out_dir, target_fps=1.0, blur_threshold=50.0,
                   similarity_threshold=8.0, min_width=300, min_height=300,
                   dry_run=False):
    """
    Extract frames from video_path into out_dir. Returns the number of frames saved
    (or that would be saved, with dry_run=True), or None if the video cannot be opened.

    target_fps: frames to sample per second of video
    blur_threshold: frames with a sharpness score below this are skipped (lower = more lenient)
    similarity_threshold: minimum difference from the last saved frame (lower = more frames kept)
    """
    video_path = Path(video_path)
    out_dir = Path(out_dir)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_path}")
        return None

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, round(video_fps / target_fps))

    print(f"\n{'=' * 60}")
    print(f"Video: {video_path.name}")
    if total_frames > 0:
        print(f"  Source FPS: {video_fps:.1f}, Duration: {total_frames / video_fps:.1f}s, "
              f"Total frames: {total_frames}")
    else:
        print(f"  Source FPS: {video_fps:.1f}, Duration: unknown (video does not report it)")
    print(f"  Sampling 1 frame every {frame_interval} source frames (~{video_fps / frame_interval:.2f} fps)")
    print(f"  Output: {out_dir.resolve()}" + ("   [DRY RUN - nothing will be written]" if dry_run else ""))
    print(f"{'=' * 60}\n")

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
    # Continue numbering after files already there, so re-runs never overwrite.
    existing_count = len(list(out_dir.glob("*.jpg"))) if out_dir.exists() else 0

    frame_idx = 0
    saved_count = 0
    skipped_blur = 0
    skipped_similar = 0
    skipped_small = 0
    last_saved_frame = None

    while True:
        # grab() advances without decoding; only sampled frames are decoded.
        if not cap.grab():
            break
        if frame_idx % frame_interval != 0:
            frame_idx += 1
            continue

        ok, frame = cap.retrieve()
        if not ok or frame is None:
            frame_idx += 1
            continue

        h, w = frame.shape[:2]
        if w < min_width or h < min_height:
            skipped_small += 1
        elif variance_of_laplacian(frame) < blur_threshold:
            skipped_blur += 1
        elif last_saved_frame is not None and \
                frame_difference(frame, last_saved_frame) < similarity_threshold:
            skipped_similar += 1
        else:
            timestamp_sec = frame_idx / video_fps
            filename = f"{video_path.stem}_{existing_count + saved_count + 1:05d}_t{timestamp_sec:.1f}s.jpg"
            if not dry_run:
                cv2.imwrite(str(out_dir / filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            last_saved_frame = frame
            saved_count += 1
            if saved_count % 20 == 0:
                print(f"  Saved {saved_count} frames so far... (at {timestamp_sec:.0f}s)")

        frame_idx += 1

    cap.release()

    verb = "would be saved" if dry_run else "saved"
    print(f"\n  Done with {video_path.name} (read {frame_idx} frames, {frame_idx / video_fps:.1f}s)")
    print(f"  Frames {verb}:{' ' * (15 - len(verb))}{saved_count}")
    print(f"  Skipped (blurry):      {skipped_blur}")
    print(f"  Skipped (too similar): {skipped_similar}")
    print(f"  Skipped (too small):   {skipped_small}")
    return saved_count


def positive(text):
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return value


def non_negative(text):
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract sharp, non-repeating frames from a video for image datasets.")
    parser.add_argument("--video", required=True, help="Path to the video file")
    parser.add_argument("--output", default="frames", help="Output folder (default: frames)")
    parser.add_argument("--label", default=None,
                        help="Optional sub-folder name inside --output, e.g. a class name")
    parser.add_argument("--fps", type=positive, default=1.0,
                        help="Frames to sample per second of video (default: 1.0)")
    parser.add_argument("--blur-threshold", type=non_negative, default=50.0,
                        help="Sharpness cutoff; lower keeps more (possibly blurry) frames (default: 50)")
    parser.add_argument("--similarity-threshold", type=non_negative, default=8.0,
                        help="Minimum difference from the last saved frame; lower keeps more (default: 8)")
    parser.add_argument("--min-width", type=int, default=300, help="Skip frames narrower than this (default: 300)")
    parser.add_argument("--min-height", type=int, default=300, help="Skip frames shorter than this (default: 300)")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be saved; write nothing")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    out_dir = Path(args.output) / args.label if args.label else Path(args.output)
    saved = extract_frames(
        video_path=args.video,
        out_dir=out_dir,
        target_fps=args.fps,
        blur_threshold=args.blur_threshold,
        similarity_threshold=args.similarity_threshold,
        min_width=args.min_width,
        min_height=args.min_height,
        dry_run=args.dry_run,
    )
    return 1 if saved is None else 0


if __name__ == "__main__":
    sys.exit(main())
