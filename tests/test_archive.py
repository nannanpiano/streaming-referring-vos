"""Tests for the track archive, on synthetic tracks."""

import numpy as np
import pytest

from rvos.archive import TrackArchive, describe
from rvos.camera import STILL, CameraMotion
from rvos.instances import FrameInstances

WIDTH, HEIGHT = 400, 200


def box_mask(x, y, w=20, h=20):
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    mask[max(y, 0) : max(y + h, 0), max(x, 0) : max(x + w, 0)] = True
    return mask


def frame(index, boxes):
    """Instances of one frame, from {track id: (x, y, w, h)}."""
    ids = sorted(boxes)
    masks = np.stack([box_mask(*boxes[i]) for i in ids]) if ids else np.zeros((0, HEIGHT, WIDTH))
    return FrameInstances(
        frame_index=index,
        track_ids=np.array(ids, dtype=np.int64),
        masks=masks.astype(bool),
        birth_scores=np.ones(len(ids)),
        presence_scores=np.ones(len(ids)),
    )


def pan(dx):
    """The camera turns so that the scene moves dx pixels on screen."""
    return CameraMotion(matrix=np.array([[1.0, 0, dx], [0, 1.0, 0]]), inliers=100, reliable=True)


def test_an_object_moving_right_on_a_still_camera():
    archive = TrackArchive(window=16)
    for t in range(17):
        archive.update(frame(t, {0: (50 + 5 * t, 90)}), STILL)
    facts = archive.facts(0)

    assert facts.visible_now and facts.frames_visible == 17
    # The window holds frames 1 to 16; its ends are each the median of three
    # positions, frames 2 and 15, which are 13 frames of 5 pixels apart.
    assert facts.recent_shift[0] == pytest.approx(65 / WIDTH, abs=1e-6)
    assert facts.recent_shift[1] == pytest.approx(0, abs=1e-6)
    assert facts.recent_shift_bodies == pytest.approx(65 / 20, rel=1e-6)
    assert "moved right" in describe(archive, [0])


def test_a_still_object_seen_by_a_panning_camera_does_not_move():
    archive = TrackArchive(window=16)
    for t in range(17):
        # The camera turns right, so the object slides left across the screen.
        archive.update(frame(t, {0: (300 - 10 * t, 90)}), STILL if t == 0 else pan(-10))
    facts = archive.facts(0)

    assert facts.position[0] < 0.5  # it did slide on screen...
    assert np.hypot(*facts.recent_shift) < 0.01  # ...but not in the scene
    text = describe(archive, [0])
    assert "stayed nearly still" in text
    assert "turned right" in text
    assert len(archive.trail(0)) == 17
    assert np.ptp(archive.trail(0)[:, 0]) < 1  # its trail is a single point


def test_a_path_back_and_forth_is_longer_than_the_net_displacement():
    archive = TrackArchive(window=16, path_stride=4)
    xs = [50 + 10 * t for t in range(9)] + [130 - 10 * t for t in range(1, 9)]
    for t, x in enumerate(xs):
        archive.update(frame(t, {0: (x, 90)}), STILL)
    facts = archive.facts(0)
    assert abs(facts.recent_shift[0]) < 0.05
    # 80 pixels out and 80 back; smoothing rounds off the turn a little.
    assert 0.3 < facts.path <= 160 / WIDTH


def test_masks_cut_off_by_an_occlusion_are_not_used_for_motion():
    archive = TrackArchive(window=16)
    for t in range(12):
        # Mostly hidden on frames 9 to 11, which would make its centre jump left.
        width = 6 if t >= 9 else 20
        archive.update(frame(t, {0: (100, 90, width, 20)}), STILL)
    assert archive.facts(0).recent_shift == pytest.approx((0, 0), abs=1e-6)
    assert archive.facts(0).frames_visible == 12


def test_an_object_shrinking_as_it_drives_away_keeps_its_motion():
    archive = TrackArchive(window=16)
    for t in range(40):
        # Drives left and away: it shrinks to a fifth of its width and height.
        size = round(60 - 1.2 * t)
        archive.update(frame(t, {0: (330 - 6 * t, 90, size, size)}), STILL)
    facts = archive.facts(0)
    assert facts.recent_shift is not None and facts.recent_shift[0] < -0.15
    assert facts.recent_growth < 0.6


def test_an_object_leaving_the_frame_is_measured_only_while_whole():
    archive = TrackArchive(window=16)
    for t in range(16):
        # Drives right at 10 pixels a frame and touches the right edge from frame 10 on.
        archive.update(frame(t, {0: (280 + 10 * t, 90)}), STILL)
    facts = archive.facts(0)
    # Measured over frames 0 to 9 only, between the medians of frames 0-2 and 7-9.
    assert facts.recent_shift[0] == pytest.approx(70 / WIDTH, abs=1e-6)


def test_an_object_mostly_cut_off_by_the_edge_has_unknown_motion():
    archive = TrackArchive(window=16)
    for t in range(16):
        # Pokes into the frame from the left edge for most of the time.
        x = -10 if t < 12 else 5 * t
        archive.update(frame(t, {0: (x, 90)}), STILL)
    facts = archive.facts(0)
    assert facts.recent_shift is None and facts.path is None
    assert "could not be measured" in describe(archive, [0])


def test_a_tiny_object_is_measured_in_percent_only():
    archive = TrackArchive(window=16)
    for t in range(10):
        archive.update(frame(t, {0: (50 + 5 * t, 90, 4, 4)}), STILL)
    facts = archive.facts(0)
    assert facts.recent_shift is not None and facts.recent_shift_bodies is None
    line = next(line for line in describe(archive, [0]).splitlines() if "Object 0" in line)
    assert "moved right" in line and "body lengths" not in line


def test_a_track_not_seen_lately_has_no_recent_motion():
    archive = TrackArchive(window=16)
    for t in range(16):
        archive.update(frame(t, {0: (20 + 5 * t, 30)} if t < 4 else {}), STILL)
    facts = archive.facts(0)
    assert facts.recent_shift is None
    assert facts.path is not None


def test_visibility_and_rankings():
    archive = TrackArchive(window=8)
    for t in range(12):
        boxes = {0: (20 + 8 * t, 30)}  # fast, on the left at first
        if t >= 4:
            boxes[1] = (300, 150, 40, 40)  # still, low and large, appears late
        if t < 6:
            boxes[2] = (200, 60)  # still, leaves at frame 6
        archive.update(frame(t, boxes), STILL)

    facts = {t: archive.facts(t) for t in archive.track_ids}
    assert facts[1].first_frame == 4 and facts[1].frames_visible == 8
    assert not facts[2].visible_now and facts[2].last_frame == 5

    text = describe(archive, [0, 1, 2, 7])
    assert "Object 7" not in text  # never seen
    assert "not visible now (last seen at frame 5)" in text
    assert "Moved farthest over the last 8 frames: 0" in text
    assert "Lowest in the frame now (often the nearest to the camera) first: 1, 0" in text
    assert "Largest on screen now first: 1, 0" in text
    assert "Visible the longest first: 0 (12 frames), 1 (8 frames), 2 (6 frames)" in text


def test_nothing_to_describe():
    archive = TrackArchive()
    assert describe(archive, [0]) == ""
