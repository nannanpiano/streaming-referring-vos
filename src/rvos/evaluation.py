"""Scoring a referring segmenter on one expression of a dataset.

Two scores are computed for every expression:

- the score of what the segmenter output, and
- an upper bound: the score it would have got had it chosen, among the tracks
  it followed, the ones that best match the annotated objects.

A low upper bound means the referred objects were not found or not tracked
well. A high upper bound with a low score means they were tracked, but the
wrong tracks were chosen.

The scores follow the MeViS protocol: every frame counts, from the first one,
against annotations made by someone who had watched the whole video. A
streaming method cannot know, on the early frames, what only later frames
show, so `summarise` also reports the scores by part of the video.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np

from rvos import rle
from rvos.metrics import boundary_accuracy, region_similarity
from rvos.mevis import Expression, MevisSplit
from rvos.scoring import best_track_ids
from rvos.video_io import iter_frames

if TYPE_CHECKING:
    from rvos.referring import ReferringSegmenter


@dataclass(frozen=True)
class ExpressionScore:
    video_id: str
    expression_id: str
    text: str
    num_targets: int
    # Noun phrase the language model gave to the detector.
    phrase: str
    num_frames: int
    # Mean over frames of the scores of the segmenter's output.
    j: float
    f: float
    # The same for the best choice among the tracks that were followed.
    upper_bound_j: float
    upper_bound_f: float
    upper_bound_track_ids: list[int]
    # All track ids that appeared, and the language model's answer to each
    # question, as [frame index, track ids it named].
    track_ids: list[int]
    selections: list
    seconds: float
    # The scores of the segmenter's output on every frame.
    frame_j: list[float]
    frame_f: list[float]

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def j_and_f(self) -> float:
        return (self.j + self.f) / 2

    @property
    def upper_bound_j_and_f(self) -> float:
        return (self.upper_bound_j + self.upper_bound_f) / 2

    def j_and_f_over(self, start: float, stop: float) -> float:
        """Mean J&F over the part of the video from fraction `start` to fraction `stop`."""
        first, last = round(start * self.num_frames), round(stop * self.num_frames)
        last = max(last, first + 1)
        return float(np.mean(self.frame_j[first:last]) + np.mean(self.frame_f[first:last])) / 2

    def answers_right(self) -> list[bool]:
        """For each question, whether the answer named exactly the best-matching tracks."""
        truth = sorted(self.upper_bound_track_ids)
        return [sorted(chosen) == truth for _, chosen in self.selections]


def score_expression(
    segmenter: ReferringSegmenter, split: MevisSplit, expression: Expression
) -> ExpressionScore:
    """Run a fresh segmenter over the expression's video and score it."""
    import torch

    object_masks = split.object_masks(expression)
    target_masks = split.target_masks(expression)

    start = time.perf_counter()
    predictions = []  # per frame: encoded output mask
    tracks = []  # per frame: track id -> encoded mask
    selections = []
    for frame in iter_frames(split.frames_dir(expression.video_id)):
        result = segmenter.step(frame)
        predictions.append(rle.encode(result.mask))
        tracks.append(
            {
                int(track_id): rle.encode(mask)
                for track_id, mask in zip(result.instances.track_ids, result.instances.masks)
            }
        )
        if result.judgement is not None:
            selections.append([result.frame_index, list(result.judgement.selected_ids)])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    best_ids = best_track_ids(tracks, object_masks)
    j, f, bound_j, bound_f = [], [], [], []
    for t, target in enumerate(target_masks):
        prediction = rle.decode(predictions[t])
        j.append(region_similarity(prediction, target))
        f.append(boundary_accuracy(prediction, target))

        best = np.zeros_like(target)
        for track_id in best_ids:
            if track_id in tracks[t]:
                best |= rle.decode(tracks[t][track_id])
        bound_j.append(region_similarity(best, target))
        bound_f.append(boundary_accuracy(best, target))

    return ExpressionScore(
        video_id=expression.video_id,
        expression_id=expression.expression_id,
        text=expression.text,
        num_targets=len(expression.object_ids),
        phrase=segmenter.phrase or "",
        num_frames=len(target_masks),
        j=float(np.mean(j)),
        f=float(np.mean(f)),
        upper_bound_j=float(np.mean(bound_j)),
        upper_bound_f=float(np.mean(bound_f)),
        upper_bound_track_ids=best_ids,
        track_ids=sorted({track_id for frame_tracks in tracks for track_id in frame_tracks}),
        selections=selections,
        seconds=seconds,
        frame_j=[round(value, 4) for value in j],
        frame_f=[round(value, 4) for value in f],
    )


def summarise(scores: list[ExpressionScore]) -> dict:
    """Mean scores over all expressions, and split by number of referred objects.

    Each group's summary gives the overall scores, the scores over each third
    of the video, and how many of the language model's answers were right.
    """
    groups = {
        "all": scores,
        "no_target": [s for s in scores if s.num_targets == 0],
        "one_target": [s for s in scores if s.num_targets == 1],
        "several_targets": [s for s in scores if s.num_targets > 1],
    }
    return {name: _mean_scores(group) for name, group in groups.items() if group}


def _mean_scores(group: list[ExpressionScore]) -> dict:
    def mean(values) -> float:
        return round(float(np.mean(list(values))), 4)

    answers = [right for s in group for right in s.answers_right()]
    return {
        "expressions": len(group),
        "J": mean(s.j for s in group),
        "F": mean(s.f for s in group),
        "J&F": mean(s.j_and_f for s in group),
        "upper_bound_J&F": mean(s.upper_bound_j_and_f for s in group),
        "J&F_first_third": mean(s.j_and_f_over(0, 1 / 3) for s in group),
        "J&F_middle_third": mean(s.j_and_f_over(1 / 3, 2 / 3) for s in group),
        "J&F_last_third": mean(s.j_and_f_over(2 / 3, 1) for s in group),
        "questions": len(answers),
        "answers_right": mean(answers) if answers else None,
    }
