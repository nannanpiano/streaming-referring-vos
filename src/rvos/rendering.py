"""Rendering a referring segmenter's run on a dataset expression for inspection."""

import textwrap
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from rvos.metrics import region_similarity
from rvos.mevis import Expression, MevisSplit
from rvos.referring import Judgement, ReferringSegmenter
from rvos.video_io import VideoWriter, iter_frames
from rvos.visualization import add_caption, draw_outline, draw_selection

GROUND_TRUTH_COLOR = (255, 255, 255)


def render_expression(
    segmenter: ReferringSegmenter,
    split: MevisSplit,
    expression: Expression,
    video_path: str | Path,
    questions_dir: str | Path | None = None,
    fps: float = 6.0,
    width: int = 960,
) -> dict:
    """Run a fresh segmenter over the expression's video and write an annotated video.

    In the video the chosen tracks are filled with colour, every track is
    outlined and numbered, and the ground truth is outlined in white. A banner
    shows the sentence, the phrase given to the detector, the current choice
    and the frame's region similarity (J).

    If `questions_dir` is given, one image per question to the language model
    is written there, showing the frames it was shown.

    Returns:
        A record of the run: the phrase, the per-frame J, and for each question
        its frame, the frames shown, the candidates, the answer and the image file.
    """
    targets = split.target_masks(expression)
    scores = []
    questions = []
    with VideoWriter(video_path, fps=fps) as writer:
        for frame, target in zip(iter_frames(split.frames_dir(expression.video_id)), targets):
            result = segmenter.step(frame)
            scores.append(region_similarity(result.mask, target))

            image = draw_selection(np.asarray(frame), result.instances, list(result.selected_ids))
            image = draw_outline(image, target, GROUND_TRUTH_COLOR, thickness=3)
            height = round(image.shape[0] * width / image.shape[1])
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

            status = (
                f"phrase: {segmenter.phrase} | frame {result.frame_index} | "
                f"chosen: {list(result.selected_ids)} | J = {scores[-1]:.2f}"
            )
            if result.judged:
                status += " | asked the language model"
            writer.write(add_caption(image, [*textwrap.wrap(expression.text, 75), status]))

            if result.judgement is not None:
                record = {
                    "frame_index": result.frame_index,
                    "frames_shown": result.judgement.frame_indices,
                    "candidate_ids": result.judgement.candidate_ids,
                    "answer": result.judgement.answer,
                    "selected_ids": list(result.judgement.selected_ids),
                    "facts": result.judgement.facts,
                }
                if questions_dir is not None:
                    path = Path(questions_dir) / f"frame_{result.frame_index:04d}.jpg"
                    _question_image(result.judgement).save(path, quality=85)
                    record["image"] = path.name
                questions.append(record)

    return {"phrase": segmenter.phrase, "frame_j": scores, "questions": questions}


def _question_image(judgement: Judgement) -> Image.Image:
    """The frames shown for one question, side by side, each labelled with its index."""
    labelled = [
        add_caption(np.asarray(frame), [f"frame {index}"])
        for frame, index in zip(judgement.frames, judgement.frame_indices)
    ]
    return Image.fromarray(np.hstack(labelled))
