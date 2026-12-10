"""Evaluate the online system and its baselines from the tracker and judge caches.

CPU only: it reads `cache_tracks.py` and `cache_judge.py` results, replays the
stream frame by frame through the decision layer, and scores the output against
MeViS annotations. Every variant is evaluated on the same expressions.

Variants:
    judge_default    Sa2VA as its authors use it: decides once, then propagates
    judge_stream     Sa2VA's latest causal mask on every frame, no tracks
    overwrite        tracks + judge, each answer replaces the last
    same_calls       overwrite, asking as often as `full` did
    full             tracks + judge + evidence + state machine + triggers
    no_accumulation, no_triggers, no_novelty, no_fallback   ablations of `full`

With --inject F, each decision variant is also run with a fault injected at a
fraction F of the video (the target forced to a wrong track), to measure recovery.

Example:
    python scripts/evaluate_online.py --split data/mevis/valid_u --sample 150 \\
        --cache-dir cache/valid_u --output results/valid_u_150 --inject 0.33 --jobs 8
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rvos.caches import CacheDir, TrackCache, load_default_masks, load_judge_calls, read_json
from rvos.cli import add_selection_args, selected_items
from rvos.mevis import MevisSplit, expression_key
from rvos.online import VARIANTS, CachedJudge, output_mask, parse_overrides, run_decider, variant
from rvos.online_metrics import identity_metrics, recovery
from rvos.scoring import best_track_ids, frame_scores, union_of_tracks

BASELINES = ("judge_default", "judge_stream")
DEFAULT_VARIANTS = ("judge_default", "judge_stream", "overwrite", "same_calls", *VARIANTS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_selection_args(parser)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", required=True, help="directory for the results")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(dict.fromkeys(DEFAULT_VARIANTS)),
        help="which systems to evaluate (default: all)",
    )
    parser.add_argument(
        "--inject", type=float, default=None, help="also inject a fault at this fraction"
    )
    parser.add_argument("--jobs", type=int, default=1, help="expressions evaluated in parallel")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="FIELD=VALUE",
        help="change DecisionConfig fields in every decision variant, e.g. judge_interval=6",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.split:
        raise SystemExit("evaluation needs --split (annotations)")
    unknown = set(args.variants) - set(DEFAULT_VARIANTS)
    if unknown:
        raise SystemExit(f"unknown variants: {sorted(unknown)}")
    items = selected_items(args)
    overrides = parse_overrides(args.set)
    tasks = [
        (
            args.split,
            args.cache_dir,
            item.video_id,
            item.expression_id,
            args.variants,
            args.inject,
            overrides,
        )
        for item in items
    ]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    records = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for number, record in enumerate(pool.map(evaluate_one, tasks), 1):
            records.append(record)
            if "missing" in record:
                print(f"[{number}/{len(tasks)}] {record['key']}: missing {record['missing']}")
                continue
            line = " ".join(
                f"{name}={result['j_and_f']:.3f}"
                for name, result in record["variants"].items()
                if "j_and_f" in result
            )
            print(f"[{number}/{len(tasks)}] {record['key']}: {line}", flush=True)

    with open(output / "records.jsonl", "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    summary = summarise(records, args.variants)
    summary["settings"] = {"inject": args.inject, "overrides": overrides}
    (output / "summary.json").write_text(json.dumps(summary, indent=1))
    (output / "summary.md").write_text(summary_table(summary))
    print(summary_table(summary))


# ---------------------------------------------------------------- one expression


def evaluate_one(task) -> dict:
    split_root, cache_root, video_id, expression_id, variants, inject, overrides = task
    split, cache = MevisSplit(split_root), CacheDir(cache_root)
    expression = next(e for e in split.expressions(video_id) if e.expression_id == expression_id)
    key = expression_key(expression)
    record = {
        "key": key,
        "video_id": video_id,
        "expression_id": expression_id,
        "text": expression.text,
        "num_targets": len(expression.object_ids),
    }

    phrase_path = cache.phrase(key)
    if not phrase_path.exists():
        return {**record, "missing": "phrase / tracks"}
    phrase = read_json(phrase_path)["phrase"]
    tracks_path = cache.tracks(video_id, phrase)
    if not tracks_path.exists():
        return {**record, "missing": "tracks"}
    tracks = TrackCache.load(tracks_path)
    causal_path, default_path = cache.judge(key, "causal"), cache.judge(key, "default")
    calls = load_judge_calls(causal_path) if causal_path.exists() else None
    defaults = load_default_masks(default_path) if default_path.exists() else None

    targets = split.target_masks(expression)
    num_frames, shape = len(targets), targets[0].shape
    if tracks.num_frames != num_frames:
        return {**record, "missing": f"tracks have {tracks.num_frames} frames, not {num_frames}"}
    encoded = [tracks.encoded_at(t) for t in range(num_frames)]
    oracle = best_track_ids(encoded, split.object_masks(expression))
    bound = [union_of_tracks(encoded[t], oracle, shape) for t in range(num_frames)]
    record.update(
        phrase=phrase,
        num_frames=num_frames,
        oracle=oracle,
        upper_bound=_scored(*frame_scores(bound, targets)),
        variants={},
    )

    full_calls = None
    order = sorted(variants, key=lambda name: name == "same_calls")  # needs `full` first
    for name in order:
        if name == "judge_default":
            if defaults is None:
                record["variants"][name] = {"missing": "default judge cache"}
                continue
            record["variants"][name] = _scored(*frame_scores(defaults, targets))
            continue
        if calls is None:
            record["variants"][name] = {"missing": "causal judge cache"}
            continue
        judge = CachedJudge(calls)
        if name == "judge_stream":
            masks = []
            for t in range(num_frames):
                call = judge.latest(t)
                masks.append(call.mask if call and call.mask is not None else np.zeros(shape, bool))
            record["variants"][name] = _scored(*frame_scores(masks, targets))
            continue

        if name == "same_calls":
            if full_calls is None:
                full_calls = _decide(tracks, judge, variant("full", **overrides), num_frames)[0]
            asked = max(1, sum(d.judge_frame is not None for d in full_calls))
            config = variant(
                "overwrite", **{**overrides, "judge_interval": max(1, round(num_frames / asked))}
            )
        else:
            config = variant(name, **overrides)
        decisions, masks = _decide(tracks, judge, config, num_frames)
        if name == "full":
            full_calls = decisions
        result = _scored(*frame_scores(masks, targets))
        result.update(identity_metrics(decisions, set(oracle)))
        result["selected"] = [list(d.selected) for d in decisions]
        result["status"] = [d.status[0] for d in decisions]
        result["hidden_frames"] = sum(d.hidden for d in decisions)
        if inject is not None:
            faulty, faulty_masks = _decide(
                tracks, judge, config, num_frames, inject_at=int(inject * num_frames)
            )
            result["fault"] = {
                **recovery(faulty, set(oracle), _injected_at(faulty)),
                **_scored(*frame_scores(faulty_masks, targets)),
            }
        record["variants"][name] = result
    return record


def _decide(tracks: TrackCache, judge, config, num_frames, inject_at=None):
    decisions, _ = run_decider(num_frames, tracks.masks_at, judge, config, inject_at=inject_at)
    shape = tracks.frame_size
    masks = [output_mask(d, tracks.masks_at(d.frame_index), shape) for d in decisions]
    return decisions, masks


def _injected_at(decisions) -> int | None:
    return next((d.frame_index for d in decisions if "fault injected" in d.events), None)


def _scored(j: list[float], f: list[float]) -> dict:
    j, f = np.asarray(j), np.asarray(f)
    thirds = np.array_split(np.arange(len(j)), 3)
    return {
        "j": float(j.mean()),
        "f": float(f.mean()),
        "j_and_f": float((j.mean() + f.mean()) / 2),
        "j_and_f_thirds": [
            float((j[part].mean() + f[part].mean()) / 2) if len(part) else None for part in thirds
        ],
    }


# ------------------------------------------------------------------------ summary


def summarise(records: list[dict], variants) -> dict:
    complete = [r for r in records if "missing" not in r]
    groups = {
        "all": complete,
        "no_target": [r for r in complete if r["num_targets"] == 0],
        "one_target": [r for r in complete if r["num_targets"] == 1],
        "several_targets": [r for r in complete if r["num_targets"] > 1],
    }
    summary = {"expressions": len(records), "complete": len(complete), "groups": {}}
    for group, members in groups.items():
        if not members:
            continue
        table = {"upper_bound": _mean([r["upper_bound"]["j_and_f"] for r in members])}
        for name in variants:
            results = [r["variants"][name] for r in members if "j_and_f" in r["variants"][name]]
            if not results:
                continue
            row = {
                "expressions": len(results),
                "J&F": _mean([x["j_and_f"] for x in results]),
                "J": _mean([x["j"] for x in results]),
                "F": _mean([x["f"] for x in results]),
                "J&F_thirds": [_mean([x["j_and_f_thirds"][k] for x in results]) for k in range(3)],
            }
            if "identity_accuracy" in results[0]:
                confirmed = [x["first_right_confirmation_fraction"] for x in results]
                reached = [c for c in confirmed if c is not None]
                row.update(
                    identity_accuracy=_mean([x["identity_accuracy"] for x in results]),
                    confirmed_right=len(reached) / len(results),
                    confirmation_time=_mean(reached) if reached else None,
                    switches=_mean([x["switches"] for x in results]),
                    wrong_switches=_mean([x["wrong_switches"] for x in results]),
                    calls_per_frame=_mean([x["calls_per_frame"] for x in results]),
                )
            faults = [x["fault"] for x in results if x.get("fault", {}).get("right_before")]
            if faults:
                recovered = [x for x in faults if x["recovered"]]
                row.update(
                    {
                        "fault_runs": len(faults),
                        "recovered": len(recovered) / len(faults),
                        "recovery_frames": (
                            _mean([x["recovery_frames"] for x in recovered]) if recovered else None
                        ),
                        "fault_J&F": _mean([x["j_and_f"] for x in faults]),
                    }
                )
            table[name] = row
        summary["groups"][group] = table
    return summary


def summary_table(summary: dict) -> str:
    lines = [f"{summary['complete']} of {summary['expressions']} expressions evaluated", ""]
    for group, table in summary["groups"].items():
        members = max(
            (row["expressions"] for row in table.values() if isinstance(row, dict)), default=0
        )
        lines += [
            f"## {group} ({members} expressions; upper bound J&F {_fmt(table['upper_bound'])})",
            "",
            (
                "| system | J&F | first / middle / last third | identity acc. | confirmed right "
                "| confirm time | switches (wrong) | calls/frame | fault recovered "
                "| recovery frames |"
            ),
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, row in table.items():
            if not isinstance(row, dict):
                continue
            thirds = " / ".join(_fmt(v) for v in row["J&F_thirds"])
            switches = (
                f"{_fmt(row['switches'], 2)} ({_fmt(row['wrong_switches'], 2)})"
                if "switches" in row
                else "-"
            )
            lines.append(
                f"| {name} | {_fmt(row['J&F'])} | {thirds} | {_fmt(row.get('identity_accuracy'))} "
                f"| {_fmt(row.get('confirmed_right'))} | {_fmt(row.get('confirmation_time'))} "
                f"| {switches} | {_fmt(row.get('calls_per_frame'))} "
                f"| {_fmt(row.get('recovered'))} | {_fmt(row.get('recovery_frames'), 1)} |"
            )
        lines.append("")
    return "\n".join(lines)


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _fmt(value, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


if __name__ == "__main__":
    main()
