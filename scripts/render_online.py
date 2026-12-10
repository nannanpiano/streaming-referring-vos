"""Render one expression as a three-panel video for presentation.

Left: Sa2VA used as its authors use it (decides once from the first frames).
Middle: the online system: every track outlined and numbered, the selected
target filled. Right: the system's state: confirmation status, the evidence for
each track, and a log of events (judge answers, confirmations, switches,
injected faults).

CPU only; reads the same caches as `evaluate_online.py`.

Examples:
    python scripts/render_online.py --split data/mevis/valid_u --video-id 3aa794eb940f \\
        --expression-id 12 --cache-dir cache/valid_u --output videos/3aa794eb940f_12.mp4

    python scripts/render_online.py --frames data/own/race --name race \\
        --sentence "the person who ends up running fastest" \\
        --cache-dir cache/own --output videos/race.mp4 --inject 0.4
"""

import argparse
import textwrap
from pathlib import Path

import cv2
import numpy as np

from rvos.caches import CacheDir, TrackCache, load_default_masks, load_judge_calls, read_json
from rvos.frames import list_frame_paths, load_frame
from rvos.mevis import MevisSplit
from rvos.online import VARIANTS, CachedJudge, parse_overrides, run_decider, variant
from rvos.video_io import VideoWriter
from rvos.visualization import track_color

PANEL_WIDTH = 460
BACKGROUND = (24, 24, 24)
STATUS_COLORS = {
    "undecided": (200, 200, 200),
    "tentative": (255, 200, 60),
    "confirmed": (90, 220, 120),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", help="MeViS split directory")
    parser.add_argument("--video-id")
    parser.add_argument("--expression-id")
    parser.add_argument("--frames", help="or: directory of frames of a video of our own")
    parser.add_argument("--name", help="its name, as given to the cache scripts")
    parser.add_argument("--sentence", help="its sentence")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--variant", default="full", choices=sorted(VARIANTS))
    parser.add_argument(
        "--inject", type=float, default=None, help="inject a fault at this fraction"
    )
    parser.add_argument("--truth", action="store_true", help="outline the annotation in white")
    parser.add_argument("--width", type=int, default=640, help="width of each video panel")
    parser.add_argument("--fps", type=float, default=6.0)
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="FIELD=VALUE", help="change DecisionConfig fields"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache = CacheDir(args.cache_dir)
    truth = None
    if args.frames:
        key, video_id, sentence, frames_dir = args.name, args.name, args.sentence, Path(args.frames)
    else:
        split = MevisSplit(args.split)
        expression = next(
            e for e in split.expressions(args.video_id) if e.expression_id == args.expression_id
        )
        key, video_id, sentence = (
            f"{args.video_id}_{args.expression_id}",
            args.video_id,
            expression.text,
        )
        frames_dir = split.frames_dir(args.video_id)
        if args.truth:
            truth = split.target_masks(expression)

    phrase = read_json(cache.phrase(key))["phrase"]
    tracks = TrackCache.load(cache.tracks(video_id, phrase))
    judge = CachedJudge(load_judge_calls(cache.judge(key, "causal")))
    default_path = cache.judge(key, "default")
    defaults = load_default_masks(default_path) if default_path.exists() else None
    paths = list_frame_paths(frames_dir)
    inject_at = int(args.inject * len(paths)) if args.inject is not None else None
    decisions, _ = run_decider(
        len(paths),
        tracks.masks_at,
        judge,
        variant(args.variant, **parse_overrides(args.set)),
        inject_at=inject_at,
    )

    log: list[str] = []
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with VideoWriter(output, fps=args.fps) as writer:
        for t, path in enumerate(paths):
            image = np.asarray(load_frame(path))
            masks = tracks.masks_at(t)
            decision = decisions[t]
            log += [
                f"{t:4d} {event}" for event in decision.events if not event.startswith("judged")
            ]

            left_title = "Sa2VA, decides once"
            left = image.copy()
            if defaults is not None:
                left = _fill(left, defaults[t], (255, 140, 0))
            else:
                left_title = "Sa2VA default: not cached"
            ours = image.copy()
            for track_id, mask in masks.items():
                if track_id in decision.selected:
                    ours = _fill(ours, mask, track_color(track_id))
            if decision.override_mask is not None:
                ours = _fill(ours, decision.override_mask, (255, 0, 255))
            for track_id, mask in masks.items():
                _outline(ours, mask, track_color(track_id), str(track_id))
            if truth is not None:
                for panel in (left, ours):
                    _outline(panel, truth[t], (255, 255, 255), None, thickness=1)

            row = np.hstack(
                [
                    _titled(_resize(left, args.width), left_title),
                    _titled(_resize(ours, args.width), f"Ours ({args.variant})"),
                ]
            )
            panel = _state_panel(row.shape[0], sentence, t, len(paths), decision, masks, log)
            writer.write(np.hstack([row, panel]))
    print(f"wrote {output}")


def _fill(image: np.ndarray, mask: np.ndarray, color, alpha: float = 0.5) -> np.ndarray:
    out = image.copy()
    out[mask] = ((1 - alpha) * out[mask] + alpha * np.array(color)).astype(np.uint8)
    return out


def _outline(image: np.ndarray, mask: np.ndarray, color, label, thickness: int = 2) -> None:
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(image, contours, -1, color, thickness)
    if label is not None and mask.any():
        ys, xs = np.nonzero(mask)
        x, y = int(xs.mean()), max(int(ys.min()) - 6, 14)
        cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)


def _resize(image: np.ndarray, width: int) -> np.ndarray:
    height = round(image.shape[0] * width / image.shape[1])
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def _titled(image: np.ndarray, title: str) -> np.ndarray:
    bar = np.full((34, image.shape[1], 3), BACKGROUND, dtype=np.uint8)
    cv2.putText(
        bar, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA
    )
    return np.vstack([bar, image])


def _state_panel(height, sentence, t, num_frames, decision, masks, log) -> np.ndarray:
    panel = np.full((height, PANEL_WIDTH, 3), BACKGROUND, dtype=np.uint8)
    y = 26

    def text(line, color=(230, 230, 230), scale=0.55, step=24):
        nonlocal y
        cv2.putText(panel, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        y += step

    for line in textwrap.wrap(f'"{sentence}"', 44)[:4]:
        text(line, (255, 255, 255))
    y += 6
    text(f"frame {t} / {num_frames - 1}")
    text(f"status: {decision.status}", STATUS_COLORS.get(decision.status, (255, 255, 255)), 0.7, 28)
    target = ",".join(str(i) for i in decision.selected) or "none"
    text(f"target: {target}", (255, 255, 255), 0.65, 26)
    flags = [
        name
        for name, on in (
            ("hidden", decision.hidden),
            ("lost", decision.lost),
            ("evidence disagrees", decision.conflict),
            ("judge mask used", decision.override_mask is not None),
        )
        if on
    ]
    if flags:
        text("; ".join(flags), (255, 120, 120))
    if decision.judge_frame is not None:
        text(f"asked the judge (frame {decision.judge_frame})", (120, 190, 255))
    y += 6
    text("evidence per track", (180, 180, 180))
    for track_id in sorted(decision.scores):
        score = decision.scores[track_id]
        color = track_color(track_id)
        visible = track_id in masks
        cv2.putText(
            panel,
            f"{track_id:>2}",
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color if visible else (110, 110, 110),
            1,
            cv2.LINE_AA,
        )
        x0, x1 = 50, 50 + int(300 * score)
        cv2.rectangle(panel, (50, y - 13), (350, y + 3), (60, 60, 60), 1)
        cv2.rectangle(
            panel, (x0, y - 13), (max(x1, x0 + 1), y + 3), color if visible else (110, 110, 110), -1
        )
        cv2.putText(
            panel,
            f"{score:.2f}",
            (360, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        y += 22
        if y > height - 170:
            break
    text(f"none: {decision.none_score:.2f}", (150, 150, 150), 0.5, 26)
    y = max(y, height - 150)
    text("events", (180, 180, 180))
    for line in log[-6:]:
        text(line[:52], (210, 210, 160), 0.45, 20)
    return panel


if __name__ == "__main__":
    main()
