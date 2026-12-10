"""Command-line options shared by the scripts that build and read caches.

Every script picks its expressions with the same options, so that the tracker
cache, the judge cache and the evaluation all cover the same expressions.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

from rvos.mevis import Expression, MevisSplit, expression_key, select_expressions


@dataclass(frozen=True)
class Item:
    """One referring sentence on one video."""

    key: str
    video_id: str
    expression_id: str
    text: str
    frames_dir: Path
    # The MeViS expression, with its annotations; None for a video of our own.
    expression: Expression | None


def add_selection_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("which expressions")
    group.add_argument("--split", help="directory of a MeViS split, e.g. data/mevis/valid_u")
    group.add_argument("--max-videos", type=int, default=None, help="only the first N videos")
    group.add_argument(
        "--expressions-per-video", type=int, default=None, help="only N expressions per video"
    )
    group.add_argument(
        "--sample", type=int, default=None, help="then N expressions at random (keeps the mix)"
    )
    group.add_argument("--seed", type=int, default=0, help="seed of the random draw")
    group.add_argument(
        "--shard",
        default="0/1",
        help="'i/n': process only every n-th expression starting at i, to split a run over GPUs",
    )
    own = parser.add_argument_group("or one video of our own (a directory of frames)")
    own.add_argument("--frames", help="directory of the video's frames, in name order")
    own.add_argument("--sentence", help="the referring sentence")
    own.add_argument("--name", help="a short name for this video and sentence")


def selected_items(args: argparse.Namespace) -> list[Item]:
    """The expressions chosen by the selection options, restricted to this shard."""
    if args.frames:
        if not (args.sentence and args.name):
            raise SystemExit("--frames needs --sentence and --name")
        items = [Item(args.name, args.name, "0", args.sentence, Path(args.frames), None)]
    elif args.split:
        split = MevisSplit(args.split)
        items = [
            Item(
                expression_key(e),
                e.video_id,
                e.expression_id,
                e.text,
                split.frames_dir(e.video_id),
                e,
            )
            for e in select_expressions(
                split,
                max_videos=args.max_videos,
                per_video=args.expressions_per_video,
                sample=args.sample,
                seed=args.seed,
            )
        ]
    else:
        raise SystemExit("give either --split or --frames")
    index, count = (int(v) for v in args.shard.split("/"))
    if not 0 <= index < count:
        raise SystemExit("--shard must be i/n with 0 <= i < n")
    return items[index::count]
