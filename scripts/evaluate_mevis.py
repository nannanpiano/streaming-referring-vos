"""Evaluate the referring baseline on a MeViS split.

Example:
    python scripts/evaluate_mevis.py \
        --split data/mevis/valid_u \
        --output outputs/mevis_valid_u_baseline \
        --sample 100
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from rvos.evaluation import ExpressionScore, score_expression, summarise
from rvos.language import VisionLanguageModel
from rvos.mevis import Expression, MevisSplit, select_expressions
from rvos.referring import ReferringConfig, ReferringSegmenter
from rvos.sam3_model import build_sam3_instance_model
from rvos.visualization import LABEL_PLACEMENTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True, help="directory of the MeViS split")
    parser.add_argument("--output", required=True, help="directory for the results")
    parser.add_argument("--sam3", default="checkpoints/sam3.pt")
    parser.add_argument("--vlm", default="checkpoints/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--max-videos", type=int, default=None, help="use only the first N videos")
    parser.add_argument(
        "--expressions-per-video",
        type=int,
        default=None,
        help="use only N expressions of each video, spread evenly over its list",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="use only N of the expressions left by the options above, drawn at random; "
        "unlike --expressions-per-video this keeps the split's mix of kinds of sentence",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the random draw")
    parser.add_argument(
        "--phrases-from",
        default=None,
        help="scores.json of an earlier run whose noun phrases to reuse, so that the language "
        "model is judged on the same tracks; expressions missing from it are skipped",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="let a language model that can think before answering do so",
    )
    defaults = ReferringConfig()
    parser.add_argument(
        "--label-placement",
        choices=LABEL_PLACEMENTS,
        default=defaults.label_placement,
        help="where track numbers are drawn on the frames shown to the language model",
    )
    parser.add_argument(
        "--trust-first-answer",
        action="store_true",
        help="output nothing, rather than every candidate, if the first answer names no track",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep the expressions already in the output's scores.json and run only the rest; "
        "the earlier run must have used the same model and options",
    )
    parser.add_argument(
        "--track-facts",
        action="store_true",
        help="also give the language model the track archive's measurements as text",
    )
    return parser.parse_args()


def expressions_to_run(split: MevisSplit, args: argparse.Namespace) -> list[Expression]:
    return select_expressions(
        split,
        max_videos=args.max_videos,
        per_video=args.expressions_per_video,
        sample=args.sample,
        seed=args.seed,
    )


def load_finished(path: Path, settings: dict) -> list[ExpressionScore]:
    """Scores of an earlier run with the same settings, to resume it; empty if there is none."""
    if not path.exists():
        return []
    earlier = json.loads(path.read_text())
    differing = [key for key, value in settings.items() if earlier.get(key) != value]
    if differing:
        raise SystemExit(f"cannot resume {path}: it was made with different {differing}")
    return [ExpressionScore(**entry) for entry in earlier["expressions"]]


def save_scores(path: Path, settings: dict, scores: list[ExpressionScore]) -> None:
    """Write the scores so far; through a temporary file, so that a crash cannot corrupt them."""
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(
            {
                **settings,
                "summary": summarise(scores),
                "expressions": [s.to_dict() for s in scores],
            },
            indent=1,
        )
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    split = MevisSplit(args.split)
    model = build_sam3_instance_model(args.sam3)
    vlm = VisionLanguageModel(args.vlm, thinking=args.thinking)
    phrases = None
    if args.phrases_from is not None:
        earlier = json.loads(Path(args.phrases_from).read_text())["expressions"]
        phrases = {(e["video_id"], str(e["expression_id"])): e["phrase"] for e in earlier}
    config = ReferringConfig(
        label_placement=args.label_placement,
        all_candidates_if_first_answer_empty=not args.trust_first_answer,
        track_facts=args.track_facts,
    )

    settings = {
        "vlm": args.vlm,
        "thinking": args.thinking,
        "phrases_from": args.phrases_from,
        "config": asdict(config),
    }
    scores_path = output_dir / "scores.json"
    scores = load_finished(scores_path, settings) if args.resume else []
    finished = {(s.video_id, str(s.expression_id)) for s in scores}
    if scores:
        print(f"resuming after {len(scores)} finished expressions", flush=True)

    for expression in expressions_to_run(split, args):
        if (expression.video_id, str(expression.expression_id)) in finished:
            continue
        phrase = None
        if phrases is not None:
            phrase = phrases.get((expression.video_id, str(expression.expression_id)))
            if phrase is None:
                continue
        score = score_expression(
            ReferringSegmenter(model, vlm, expression.text, config, phrase=phrase),
            split,
            expression,
        )
        scores.append(score)
        torch.cuda.empty_cache()
        print(
            f"{expression.video_id}/{expression.expression_id:>3} "
            f"J&F {score.j_and_f:.3f} (upper bound {score.upper_bound_j_and_f:.3f}) "
            f"phrase={score.phrase!r} targets={score.num_targets} | {expression.text}",
            flush=True,
        )
        # Written after every expression, so that a long run can be inspected or resumed.
        save_scores(scores_path, settings, scores)

    print(json.dumps(summarise(scores), indent=2))


if __name__ == "__main__":
    main()
