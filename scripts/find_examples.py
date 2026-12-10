"""List expressions worth showing, from an `evaluate_online.py` run.

Reads records.jsonl and prints, for each kind of example, the best candidates:

- corrected: the system changed its target to the right one during the video,
  and ends far above Sa2VA's decide-once answer;
- confirmed late: the right target was confirmed only after some time, i.e.
  the first frames were not enough, and the system waited for evidence;
- kept through occlusion: the chosen target was out of sight for a while, was
  kept rather than replaced, and is right at the end;
- recovered: after an injected fault, the system returned to the right target;
- failures: the system is far below the hindsight-best tracks.

Each line gives the command-line ids for `render_online.py`.

Example:
    python scripts/find_examples.py results/valid_u_150/records.jsonl --top 5
"""

import argparse
import json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("records", help="records.jsonl written by evaluate_online.py")
    parser.add_argument("--variant", default="full")
    parser.add_argument("--baseline", default="judge_default")
    parser.add_argument("--top", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.records) as f:
        records = [json.loads(line) for line in f]
    rows = []
    for record in records:
        ours = record.get("variants", {}).get(args.variant, {})
        base = record.get("variants", {}).get(args.baseline, {})
        if "j_and_f" not in ours:
            continue
        selected = ours.get("selected", [])
        oracle = set(record["oracle"])
        rows.append(
            {
                "record": record,
                "ours": ours["j_and_f"],
                "base": base.get("j_and_f"),
                "gain": ours["j_and_f"] - base["j_and_f"] if "j_and_f" in base else None,
                "right_switches": ours.get("right_switches", 0),
                "confirm_time": ours.get("first_right_confirmation_fraction"),
                "hidden": ours.get("hidden_frames", 0),
                "right_at_end": bool(selected) and set(selected[-1]) == oracle,
                "fault": ours.get("fault", {}),
                "gap": record["upper_bound"]["j_and_f"] - ours["j_and_f"],
            }
        )

    def show(title, chosen):
        print(f"\n## {title}")
        for row in chosen[: args.top]:
            r = row["record"]
            base = "-" if row["base"] is None else f"{row['base']:.2f}"
            print(
                f"--video-id {r['video_id']} --expression-id {r['expression_id']}  "
                f"ours {row['ours']:.2f} vs decide-once {base} "
                f"(upper bound {r['upper_bound']['j_and_f']:.2f})  | {r['text']}"
            )

    by_gain = sorted((r for r in rows if r["gain"] is not None), key=lambda r: -r["gain"])
    show("corrected", [r for r in by_gain if r["right_switches"] > 0 and r["right_at_end"]])
    show(
        "confirmed late",
        sorted(
            (r for r in rows if r["confirm_time"] is not None and r["confirm_time"] > 0.2),
            key=lambda r: -r["ours"],
        ),
    )
    show("kept through occlusion", [r for r in by_gain if r["hidden"] > 0 and r["right_at_end"]])
    show(
        "recovered after an injected fault",
        sorted(
            (r for r in rows if r["fault"].get("right_before") and r["fault"].get("recovered")),
            key=lambda r: r["fault"]["recovery_frames"],
        ),
    )
    show("failures", sorted(rows, key=lambda r: -r["gap"]))


if __name__ == "__main__":
    main()
