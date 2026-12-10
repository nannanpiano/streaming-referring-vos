"""Run Sa2VA, the judge, over each expression and cache its answers.

Needs a GPU and an environment where Sa2VA loads (see docs/online.md); it does
not need SAM 3's environment or the tracker cache.

Two modes:

- causal: at every `--every`-th frame t, Sa2VA is shown `--frames-per-call`
  frames chosen among 0..t (`rvos.online.select_context_frames`) and its mask on
  frame t is kept. Each answer depends on past frames only, which is what lets
  the online system read them later as if it had asked at time t.
- default: Sa2VA is run once on the whole video, as its authors use it. Its
  language model then sees only the first five frames and the mask is
  propagated from there; this is the "decide once" baseline.

Existing files are kept unless --overwrite, so an interrupted run can be resumed.

Example (4 GPUs):
    for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$i python scripts/cache_judge.py \\
            --split data/mevis/valid_u --sample 150 --cache-dir cache/valid_u \\
            --model checkpoints/Sa2VA-Qwen3-VL-4B-SAM3 --mode both --shard $i/4 &
    done; wait
"""

import argparse
import time

from rvos import rle
from rvos.caches import CacheDir, write_json
from rvos.cli import add_selection_args, selected_items
from rvos.frames import list_frame_paths, load_frame
from rvos.online import select_context_frames
from rvos.sa2va_judge import PROMPT_TEMPLATE, Sa2VAJudge, make_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_selection_args(parser)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--model", default="checkpoints/Sa2VA-Qwen3-VL-4B-SAM3")
    parser.add_argument("--mode", choices=("causal", "default", "both"), default="both")
    parser.add_argument("--every", type=int, default=2, help="ask at every N-th frame")
    parser.add_argument("--frames-per-call", type=int, default=5)
    parser.add_argument("--prompt-template", default=PROMPT_TEMPLATE)
    parser.add_argument(
        "--video-as-paths", action="store_true", help="for Sa2VA checkpoints that take frame paths"
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache = CacheDir(args.cache_dir)
    judge = Sa2VAJudge(
        args.model, prompt_template=args.prompt_template, video_as_paths=args.video_as_paths
    )
    modes = ("causal", "default") if args.mode == "both" else (args.mode,)
    items = selected_items(args)

    for number, item in enumerate(items, 1):
        paths = list_frame_paths(item.frames_dir)
        frame = _frame_loader(paths)
        meta = {
            "key": item.key,
            "video_id": item.video_id,
            "expression_id": item.expression_id,
            "text": item.text,
            "model": args.model,
            "prompt": make_prompt(item.text, args.prompt_template),
            "num_frames": len(paths),
        }

        if "causal" in modes:
            path = cache.judge(item.key, "causal")
            if path.exists() and not args.overwrite:
                print(f"[{number}/{len(items)}] {item.key}: causal answers cached", flush=True)
            else:
                times = list(range(0, len(paths), args.every))
                if times[-1] != len(paths) - 1:
                    times.append(len(paths) - 1)
                calls = []
                for t in times:
                    context = select_context_frames(t, args.frames_per_call)
                    start = time.perf_counter()
                    answer = judge.segment(
                        [frame(i) for i in context],
                        item.text,
                        paths=[str(paths[i]) for i in context],
                    )
                    mask = answer.masks[-1]
                    calls.append(
                        {
                            "t": t,
                            "context": context,
                            "mask": rle.encode(mask) if mask.any() else None,
                            "answer": answer.text,
                            "num_objects": answer.num_objects,
                            "seconds": round(time.perf_counter() - start, 3),
                        }
                    )
                write_json(
                    path,
                    {
                        **meta,
                        "mode": "causal",
                        "every": args.every,
                        "frames_per_call": args.frames_per_call,
                        "calls": calls,
                    },
                )
                seconds = sum(c["seconds"] for c in calls) / len(calls)
                named = sum(c["mask"] is not None for c in calls)
                print(
                    f"[{number}/{len(items)}] {item.key}: {len(calls)} causal answers, "
                    f"{seconds:.2f} s each, {named} named an object",
                    flush=True,
                )

        if "default" in modes:
            path = cache.judge(item.key, "default")
            if path.exists() and not args.overwrite:
                print(f"[{number}/{len(items)}] {item.key}: default answer cached", flush=True)
            else:
                start = time.perf_counter()
                answer = judge.segment(
                    [frame(i) for i in range(len(paths))],
                    item.text,
                    paths=[str(p) for p in paths],
                )
                write_json(
                    path,
                    {
                        **meta,
                        "mode": "default",
                        "answer": answer.text,
                        "num_objects": answer.num_objects,
                        "seconds": round(time.perf_counter() - start, 3),
                        "masks": [rle.encode(m) for m in answer.masks],
                    },
                )
                print(
                    f"[{number}/{len(items)}] {item.key}: default answer, "
                    f"{answer.num_objects} object(s), {time.perf_counter() - start:.1f} s",
                    flush=True,
                )


def _frame_loader(paths):
    """Load frames on first use and keep them, since answers share many frames."""
    loaded = {}

    def frame(i: int):
        if i not in loaded:
            loaded[i] = load_frame(paths[i])
        return loaded[i]

    return frame


if __name__ == "__main__":
    main()
