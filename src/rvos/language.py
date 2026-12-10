"""Questions put to a vision-language model about a referring sentence."""

import json
import re
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

PHRASE_PROMPT = """\
A segmentation model has to find the objects described by this sentence in a video:

"{sentence}"

The segmentation model only understands a short noun phrase naming a kind of \
object, such as "elephant", "person" or "red car". Looking at this first frame \
of the video, which kind of object does the sentence refer to?

Answer with the noun phrase only: singular, lower case, at most three words."""

SELECTION_PROMPT = """\
These are {num_frames} frames of a video in time order; the last one is the \
current frame. Some objects are outlined in colour and labelled with a number. \
The same number marks the same object in every frame.

Sentence: "{sentence}"

Which of the numbered objects does the sentence refer to? It may be one object, \
several, or none of them. The numbers in use are: {candidates}.

Answer with a JSON list of numbers only, for example [2], [0, 3] or []."""

SELECTION_WITH_FACTS_PROMPT = """These are {num_frames} frames of a video in time order; the last one is the current frame. Some objects are outlined in colour and labelled with a number. The same number marks the same object in every frame.

Sentence: "{sentence}"

The frames show only the last moments. The following measurements, taken from every frame so far, describe what each numbered object has done:

{facts}

Which of the numbered objects does the sentence refer to? Use both the frames and the measurements. It may be one object, several, or none of them. The numbers in use are: {candidates}.

Answer with a JSON list of numbers only, for example [2], [0, 3] or []."""


class VisionLanguageModel:
    """A chat vision-language model loaded from a local directory.

    Tested with Qwen2.5-VL, Qwen3-VL and Qwen3.5. Models that think before they
    answer, such as Qwen3.5, are asked to answer directly unless `thinking` is
    set: the answers are short, and thinking would make every question far slower.
    """

    def __init__(self, model_path: str | Path, device: str = "cuda", thinking: bool = False):
        self.thinking = thinking
        self.processor = AutoProcessor.from_pretrained(model_path)
        # Only templates of models that can think read this switch; passing it
        # to the others makes the processor warn about an unknown argument.
        template = self.processor.chat_template or ""
        self._template_options = (
            {"enable_thinking": thinking} if "enable_thinking" in template else {}
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16
        ).to(device)
        self.model.eval()

    @torch.inference_mode()
    def ask(self, images: list[Image.Image], prompt: str, max_new_tokens: int = 64) -> str:
        """Return the model's answer to `prompt` about `images`."""
        content = [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": prompt})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **self._template_options,
        ).to(self.model.device)
        output_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        answer_ids = output_ids[0, inputs["input_ids"].shape[1] :]
        return self.processor.decode(answer_ids, skip_special_tokens=True).strip()


def propose_phrase(vlm: VisionLanguageModel, frame: Image.Image, sentence: str) -> str:
    """Turn a referring sentence into the noun phrase to give the detector."""
    answer = vlm.ask([frame], PHRASE_PROMPT.format(sentence=sentence), max_new_tokens=16)
    return parse_phrase(answer)


def select_tracks(
    vlm: VisionLanguageModel,
    marked_frames: list[Image.Image],
    sentence: str,
    candidate_ids: list[int],
    facts: str = "",
) -> tuple[list[int], str]:
    """Ask which of the marked tracks the sentence refers to.

    Args:
        marked_frames: frames in time order, with each candidate outlined and
            labelled with its track id.
        candidate_ids: the track ids that may be chosen.
        facts: measurements of the tracks over the whole stream so far, as
            text (see `rvos.archive.describe`); left out of the prompt if empty.

    Returns:
        The chosen track ids and the model's answer as text. The ids are a
        subset of `candidate_ids`, and empty if the model chose none or its
        answer could not be read.
    """
    template = SELECTION_WITH_FACTS_PROMPT if facts else SELECTION_PROMPT
    prompt = template.format(
        num_frames=len(marked_frames),
        sentence=sentence,
        facts=facts,
        candidates=", ".join(str(i) for i in candidate_ids),
    )
    answer = vlm.ask(marked_frames, prompt, max_new_tokens=32)
    return parse_track_ids(answer, candidate_ids), answer


def parse_phrase(answer: str) -> str:
    """Clean a model answer into a short lower-case noun phrase."""
    first_line = answer.strip().splitlines()[0] if answer.strip() else ""
    phrase = first_line.strip(" \t\"'`.,:;").lower()
    return " ".join(phrase.split()[:3])


def parse_track_ids(answer: str, candidate_ids: list[int]) -> list[int]:
    """Read a JSON list of track ids from a model answer, keeping valid ids only."""
    match = re.search(r"\[[^\[\]]*\]", answer)
    if match is None:
        return []
    try:
        values = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    allowed = set(candidate_ids)
    chosen = []
    for value in values:
        is_integer = isinstance(value, int) and not isinstance(value, bool)
        if is_integer and value in allowed and value not in chosen:
            chosen.append(value)
    return chosen
