"""Sa2VA as the judge: given frames and a sentence, the mask of what the sentence means.

Sa2VA (https://github.com/bytedance/Sa2VA) is a multimodal model trained for
referring segmentation. Its `predict_forward(video=..., text=...)` shows the
first five of the given frames to the language model, which answers with one
`[SEG]` token per referred object; each token prompts a SAM tracker that
propagates a mask over all the given frames. It returns one (T, H, W) boolean
array per `[SEG]` token. If it answers with no `[SEG]`, it names nothing.

Used as Sa2VA intends ("default"), the whole video is passed once: the language
model decides from the first five frames, and the tracker carries that decision
to the end, never revising it. Used as a judge ("causal"), it is called
repeatedly, each time on a few frames up to time t (`rvos.online.select_context_frames`),
and only its mask on frame t is kept.

Written for ByteDance/Sa2VA-Qwen3-VL-4B-SAM3. The calling convention was read
from that model's code on Hugging Face; this wrapper has not been run on a GPU
by its author, so check its output on a few videos first (`scripts/check_judge.py`).
"""

import inspect
from dataclasses import dataclass

import numpy as np
from PIL import Image

PROMPT_TEMPLATE = "<image>Please segment {sentence}."


def make_prompt(sentence: str, template: str = PROMPT_TEMPLATE) -> str:
    """The question put to Sa2VA for a referring sentence."""
    text = sentence.strip().rstrip(".")
    if len(text) > 1 and text[0].isupper() and not text[1].isupper():
        text = text[0].lower() + text[1:]
    return template.format(sentence=text)


@dataclass(frozen=True)
class Sa2VAAnswer:
    # (T, H, W) union of the masks of every object it named, on every given frame.
    masks: np.ndarray
    # Its answer as text, with the [SEG] tokens in it.
    text: str
    # Number of [SEG] tokens, i.e. objects it named.
    num_objects: int


class Sa2VAJudge:
    """A Sa2VA checkpoint loaded from a local directory or the Hugging Face hub."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        prompt_template: str = PROMPT_TEMPLATE,
        video_as_paths: bool = False,
    ):
        """
        Args:
            video_as_paths: pass frames as file paths rather than PIL images.
                The Qwen-based Sa2VA checkpoints need images; some older ones
                expect paths.
        """
        import torch
        from transformers import AutoModel, AutoProcessor, AutoTokenizer

        self.prompt_template = prompt_template
        self.video_as_paths = video_as_paths
        self.model = (
            AutoModel.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            )
            .eval()
            .to(device)
        )
        processor = tokenizer = None
        try:
            processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        except Exception:  # noqa: BLE001 - some checkpoints ship a tokenizer only
            processor = None
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        except Exception:  # noqa: BLE001
            tokenizer = getattr(processor, "tokenizer", None)
        # Checkpoints differ in which of the two `predict_forward` accepts.
        accepted = inspect.signature(self.model.predict_forward).parameters
        self._extra = {}
        if "processor" in accepted:
            self._extra["processor"] = processor
        if "tokenizer" in accepted:
            self._extra["tokenizer"] = tokenizer

    def segment(
        self,
        frames: list[Image.Image],
        sentence: str,
        paths: list[str] | None = None,
    ) -> Sa2VAAnswer:
        """Ask for the objects the sentence refers to, on the given frames.

        All frames must have the same size. Returned masks have that size.
        """
        import torch

        if not frames:
            raise ValueError("no frames given")
        video = paths if self.video_as_paths else frames
        if self.video_as_paths and paths is None:
            raise ValueError("this judge needs frame paths")
        with torch.inference_mode():
            output = self.model.predict_forward(
                video=video, text=make_prompt(sentence, self.prompt_template), **self._extra
            )
        width, height = frames[0].size
        union = np.zeros((len(frames), height, width), dtype=bool)
        predicted = output.get("prediction_masks") or []
        for masks in predicted:
            masks = np.asarray(masks).astype(bool)
            if masks.shape != union.shape:
                raise ValueError(
                    f"Sa2VA returned masks of shape {masks.shape}, expected {union.shape}"
                )
            union |= masks
        return Sa2VAAnswer(union, str(output.get("prediction", "")), len(predicted))
