"""Check Sa2VA on a few expressions before caching a whole benchmark.

Answers four questions in a few minutes:
  1. Does the checkpoint load and answer on this machine?
  2. Is it as good as reported? (J&F of its default use, against MeViS annotations)
  3. How long does one call take, and how much GPU memory?
  4. Does it still work when shown only past frames? (J&F of its causal answers)

Writes report.json and, per expression, a picture of the last frame with the
default mask (orange) and the causal mask (cyan) to --output.

Example:
    python scripts/check_judge.py --split data/mevis/valid_u --sample 10 --seed 1 \\
        --model checkpoints/Sa2VA-Qwen3-VL-4B-SAM3 --output results/check_judge
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from rvos.cli import add_selection_args, selected_items
from rvos.frames import list_frame_paths, load_frame
from rvos.mevis import MevisSplit
from rvos.online import select_context_frames
from rvos.sa2va_judge import PROMPT_TEMPLATE, Sa2VAJudge
from rvos.scoring import frame_scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_selection_args(parser)
    parser.add_argument("--model", default="checkpoints/Sa2VA-Qwen3-VL-4B-SAM3")
    parser.add_argument("--output", required=True)
    parser.add_argument("--every", type=int, default=8, help="causal answers every N frames")
    parser.add_argument("--frames-per-call", type=int, default=5)
    parser.add_argument("--prompt-template", default=PROMPT_TEMPLATE)
    parser.add_argument("--video-as-paths", action="store_true")
    return parser.parse_args()


def main() -> None:
    import torch

    args = parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    judge = Sa2VAJudge(
        args.model, prompt_template=args.prompt_template, video_as_paths=args.video_as_paths
    )
    print(f"loaded {args.model} in {time.perf_counter() - start:.0f} s", flush=True)
    split = MevisSplit(args.split) if args.split else None

    rows = []
    for item in selected_items(args):
        paths = list_frame_paths(item.frames_dir)
        frames = [load_frame(p) for p in paths]
        torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()
        default = judge.segment(frames, item.text, paths=[str(p) for p in paths])
        default_seconds = time.perf_counter() - start

        causal, seconds, current = [], [], np.zeros_like(default.masks[0])
        answers = {}
        for t in range(len(frames)):
            if t % args.every == 0:
                context = select_context_frames(t, args.frames_per_call)
                start = time.perf_counter()
                answer = judge.segment(
                    [frames[i] for i in context], item.text, paths=[str(paths[i]) for i in context]
                )
                seconds.append(time.perf_counter() - start)
                current = answer.masks[-1]
                answers[t] = answer.text
            causal.append(current)

        row = {
            "key": item.key,
            "text": item.text,
            "frames": len(frames),
            "default_seconds": round(default_seconds, 2),
            "default_objects": default.num_objects,
            "default_answer": default.text,
            "seconds_per_causal_call": round(float(np.mean(seconds)), 3),
            "causal_answers": answers,
            "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
        }
        if split is not None and item.expression is not None:
            targets = split.target_masks(item.expression)
            row["default_j_and_f"] = round(float(np.mean(frame_scores(default.masks, targets))), 4)
            row["causal_j_and_f"] = round(float(np.mean(frame_scores(causal, targets))), 4)
        rows.append(row)
        _picture(frames[-1], default.masks[-1], causal[-1]).save(output / f"{item.key}.jpg")
        print(
            f"{item.key}: default J&F {row.get('default_j_and_f', '-')}, "
            f"causal J&F {row.get('causal_j_and_f', '-')}, "
            f"{row['seconds_per_causal_call']} s/call, peak {row['peak_gpu_gib']} GiB | {item.text}",
            flush=True,
        )

    summary = {
        "model": args.model,
        "expressions": len(rows),
        "mean_default_j_and_f": _mean(r.get("default_j_and_f") for r in rows),
        "mean_causal_j_and_f": _mean(r.get("causal_j_and_f") for r in rows),
        "mean_seconds_per_causal_call": _mean(r["seconds_per_causal_call"] for r in rows),
        "peak_gpu_gib": max((r["peak_gpu_gib"] for r in rows), default=None),
    }
    (output / "report.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


def _picture(frame: Image.Image, default: np.ndarray, causal: np.ndarray) -> Image.Image:
    image = np.asarray(frame).copy()
    for mask, color in ((default, (255, 140, 0)), (causal, (0, 220, 255))):
        image[mask] = (0.5 * image[mask] + 0.5 * np.array(color)).astype(np.uint8)
    return Image.fromarray(image)


def _mean(values):
    values = [v for v in values if v is not None]
    return round(float(np.mean(values)), 4) if values else None


if __name__ == "__main__":
    main()
