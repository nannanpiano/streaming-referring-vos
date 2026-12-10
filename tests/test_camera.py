"""Tests for estimating the camera's motion, on synthetic frames."""

import cv2
import numpy as np
import pytest

from rvos.camera import CameraMotionEstimator


def textured_scene(height=480, width=1200, seed=0):
    """A random texture, smoothed so that it has corners that optical flow can follow."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, size=(height // 8, width // 8), dtype=np.uint8)
    image = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
    return np.repeat(image[:, :, None], 3, axis=2)


def view(scene, x, size=(360, 640)):
    """The part of the scene a camera looking at column x sees."""
    height, width = size
    return np.ascontiguousarray(scene[:height, x : x + width])


def no_objects(frame):
    return np.zeros((0, *frame.shape[:2]), dtype=bool)


def test_a_panning_camera_moves_the_scene_the_other_way():
    scene = textured_scene()
    estimator = CameraMotionEstimator()
    estimator.step(view(scene, 100), no_objects(view(scene, 100)))
    # The camera turns right by 12 pixels, so the scene moves 12 pixels left.
    motion = estimator.step(view(scene, 112), no_objects(view(scene, 112)))

    assert motion.reliable
    assert motion.matrix[0, 2] == pytest.approx(-12, abs=0.5)
    assert motion.matrix[1, 2] == pytest.approx(0, abs=0.5)
    assert motion.scale == pytest.approx(1, abs=0.01)


def test_the_estimate_is_in_pixels_of_the_full_frame():
    scene = textured_scene(height=1200, width=2400)
    estimator = CameraMotionEstimator(max_side=640)
    first, second = view(scene, 100, (1080, 1920)), view(scene, 140, (1080, 1920))
    estimator.step(first, no_objects(first))
    motion = estimator.step(second, no_objects(second))
    assert motion.matrix[0, 2] == pytest.approx(-40, abs=2)


def test_a_moving_object_does_not_count_as_camera_motion():
    scene = textured_scene()
    estimator = CameraMotionEstimator()
    frames, masks = [], []
    for x in (100, 160):
        frame = view(scene, 0).copy()
        # A large textured object, moving right, on a camera that stands still.
        frame[100:300, x : x + 250] = view(textured_scene(seed=1), 0)[:200, :250]
        mask = np.zeros(frame.shape[:2], dtype=bool)
        mask[100:300, x : x + 250] = True
        frames.append(frame)
        masks.append(mask[None])

    estimator.step(frames[0], masks[0])
    motion = estimator.step(frames[1], masks[1])
    assert motion.reliable
    assert motion.matrix[0, 2] == pytest.approx(0, abs=0.5)


def test_a_featureless_frame_gives_an_unreliable_identity():
    flat = np.full((360, 640, 3), 128, dtype=np.uint8)
    estimator = CameraMotionEstimator()
    estimator.step(flat, no_objects(flat))
    motion = estimator.step(flat, no_objects(flat))
    assert not motion.reliable
    assert np.allclose(motion.matrix, np.eye(2, 3))
