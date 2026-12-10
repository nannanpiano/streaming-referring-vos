"""Measures of the online behaviour of the decision layer.

J and F score the masks frame by frame, against annotations made by someone who
had seen the whole video. They do not say how a streaming system got there: how
soon it settled on the right object, whether it changed its mind for the better
or the worse, how fast it recovered from a mistake. These do.

All of them compare the selected tracks with the "oracle" tracks, the tracks
that best match the annotation over the whole video (`rvos.scoring.best_track_ids`).
They are diagnostics computed after the run; nothing here feeds a decision.
"""

from collections.abc import Sequence

import numpy as np

from rvos.online import CONFIRMED, FrameDecision


def identity_metrics(decisions: Sequence[FrameDecision], oracle: set[int]) -> dict:
    """How the selected tracks compare with the oracle tracks over a stream.

    Returns:
        identity_accuracy: share of frames whose selection is exactly the oracle.
        first_right_confirmation: first frame confirmed on the oracle, or None.
        first_right_confirmation_fraction: the same as a fraction of the video.
        switches, right_switches, wrong_switches: target changes made while a
            target was confirmed; right ones land on the oracle, wrong ones leave it.
        judge_calls, calls_per_frame: how often the judge was read.
    """
    num_frames = len(decisions)
    right = [set(d.selected) == oracle for d in decisions]
    first_confirm = next(
        (d.frame_index for d, ok in zip(decisions, right) if ok and d.status == CONFIRMED),
        None,
    )
    switches = right_switches = wrong_switches = 0
    previous = set()
    for d in decisions:
        if any(event.startswith("switch") for event in d.events):
            switches += 1
            after = set(d.selected)
            if previous != oracle and after == oracle:
                right_switches += 1
            elif previous == oracle and after != oracle:
                wrong_switches += 1
        previous = set(d.selected)
    calls = sum(d.judge_frame is not None for d in decisions)
    return {
        "identity_accuracy": float(np.mean(right)) if right else 0.0,
        "first_right_confirmation": first_confirm,
        "first_right_confirmation_fraction": (
            first_confirm / num_frames if first_confirm is not None else None
        ),
        "switches": switches,
        "right_switches": right_switches,
        "wrong_switches": wrong_switches,
        "judge_calls": calls,
        "calls_per_frame": calls / num_frames if num_frames else 0.0,
    }


def recovery(decisions: Sequence[FrameDecision], oracle: set[int], injected: int | None) -> dict:
    """How the system recovered after a fault was injected at frame `injected`.

    Returns:
        injected: the frame, or None if no fault could be injected.
        right_before: whether the selection was the oracle just before the
            fault; recovery is only meaningful for these runs.
        recovered: whether the selection returned to the oracle afterwards.
        recovery_frames: frames from the injection to that return, or None.
    """
    if injected is None:
        return {"injected": None, "right_before": None, "recovered": None, "recovery_frames": None}
    right_before = injected > 0 and set(decisions[injected - 1].selected) == oracle
    for d in decisions[injected:]:
        if set(d.selected) == oracle:
            return {
                "injected": injected,
                "right_before": right_before,
                "recovered": True,
                "recovery_frames": d.frame_index - injected,
            }
    return {
        "injected": injected,
        "right_before": right_before,
        "recovered": False,
        "recovery_frames": None,
    }
