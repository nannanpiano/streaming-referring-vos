"""Frame-by-frame detection and tracking of every instance of a noun phrase."""

import copy

import numpy as np
import torch
from PIL import Image
from sam3.model.io_utils import load_resource_as_video_frames

from rvos.instances import FrameInstances
from rvos.sam3_model import Sam3InstanceModel

# Entries of SAM 3's inference state that hold one value per frame, with the
# value a frame starts with.
_PER_FRAME_STATE = {
    "previous_stages_out": None,
    "per_frame_raw_point_input": None,
    "per_frame_raw_box_input": None,
    "per_frame_visual_prompt": None,
    "per_frame_geometric_prompt": None,
    "per_frame_cur_step": 0,
}


class InstanceTracker:
    """Detects and tracks all instances of a phrase, one frame at a time.

    Frames are passed in one by one through `step`. The model only ever has
    access to the newest frame and to its own state from earlier frames, so the
    result for a frame cannot depend on any later frame.

    Tracker memory is kept for every past frame, so GPU memory grows with the
    length of the stream.
    """

    def __init__(self, model: Sam3InstanceModel, phrase: str):
        self.model = model
        self.phrase = phrase
        self._state = None
        self._frames = _LatestFrame()

    @torch.inference_mode()
    def step(self, frame: Image.Image) -> FrameInstances:
        """Process the next frame of the stream and return its instances."""
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if self._state is None:
                outputs = self._first_step(frame)
            else:
                outputs = self._next_step(frame)

        frame_index = self._state["num_frames"] - 1
        track_ids = outputs["out_obj_ids"]
        presence = self._state["tracker_metadata"]["obj_id_to_tracker_score_frame_wise"][
            frame_index
        ]
        return FrameInstances(
            frame_index=frame_index,
            track_ids=track_ids,
            masks=outputs["out_binary_masks"],
            birth_scores=outputs["out_probs"],
            presence_scores=np.array(
                [float(presence.get(track_id, 0.0)) for track_id in track_ids], dtype=np.float32
            ),
        )

    def _first_step(self, frame: Image.Image) -> dict:
        # Build SAM 3's state the official way for a one-frame video, then swap
        # its frame tensor for a buffer that only exposes the newest frame.
        self._state = self.model.init_state([frame])
        batch = self._state["input_batch"]
        self._frames.push(batch.img_batch[0])
        batch.img_batch = self._frames
        # Setting the text prompt also runs inference on the frame.
        _, outputs = self.model.add_prompt(self._state, frame_idx=0, text_str=self.phrase)
        self._state["cached_frame_outputs"].clear()
        return outputs

    def _next_step(self, frame: Image.Image) -> dict:
        state = self._state
        frame_index = state["num_frames"]
        self._frames.push(self._preprocess(frame))

        # Extend every per-frame structure of the state by one frame.
        batch = state["input_batch"]
        find_input = copy.deepcopy(batch.find_inputs[0])
        find_input.img_ids[...] = frame_index
        batch.find_inputs.append(find_input)
        batch.find_targets.append(None)
        batch.find_metadatas.append(None)
        for key, initial_value in _PER_FRAME_STATE.items():
            state[key].append(initial_value)

        # The model reads the video length in several places. Keeping it equal
        # to the number of frames received so far stops the detector from
        # pre-computing the next frame, and lets each track advance by one.
        state["num_frames"] = frame_index + 1
        for tracker_state in state["tracker_inference_states"]:
            tracker_state["num_frames"] = frame_index + 1

        raw = self.model._run_single_frame_inference(state, frame_index, reverse=False)
        outputs = self.model._postprocess_output(state, raw)
        state["cached_frame_outputs"].clear()
        return outputs

    def _preprocess(self, frame: Image.Image) -> torch.Tensor:
        """Resize and normalise a frame exactly as SAM 3 does when loading a video."""
        frames, _, _ = load_resource_as_video_frames(
            [frame],
            image_size=self.model.image_size,
            offload_video_to_cpu=False,
            img_mean=self.model.image_mean,
            img_std=self.model.image_std,
        )
        return frames[0]


class _LatestFrame:
    """Stands in for the tensor of all video frames, holding only the newest.

    SAM 3 indexes the video by frame number. This buffer answers for the newest
    frame only and raises for any other, so an attempt to read a frame that is
    not the current one fails instead of passing silently.
    """

    def __init__(self):
        self._index = -1
        self._frame = None

    def push(self, frame: torch.Tensor) -> None:
        self._index += 1
        self._frame = frame

    def __len__(self) -> int:
        return self._index + 1

    def __getitem__(self, index: int) -> torch.Tensor:
        if index != self._index:
            raise IndexError(
                f"frame {index} requested, but only the newest frame ({self._index}) is available"
            )
        return self._frame
