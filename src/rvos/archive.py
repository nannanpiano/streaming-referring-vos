"""A record of what every track has done so far, measured from its masks.

The vision-language model is shown only a few recent frames, and judges motion
from them poorly. Most of what a referring sentence says about motion, place
and time, though, can be measured directly from the masks of the tracks: where
an object is, how large it is, how far and in which direction it moved, how
long it has been visible. The archive records these for every track on every
frame, and turns them into short facts the language model can read.

Positions are kept in two coordinate systems:

- image coordinates: pixels of the frame the object was seen on;
- scene coordinates: pixels of the first frame, obtained by undoing the
  camera's estimated motion (see `rvos.camera`), so that an object that stands
  still keeps the same position while the camera pans or zooms.

All motion facts are measured in scene coordinates. They are expressed in two
units: a percentage of the frame width, and the object's own size ("body
lengths", the square root of its typical area), which makes a near and a far
object moving at the same speed look alike.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from rvos.camera import CameraMotion
from rvos.instances import FrameInstances

# Below this share of its typical area at the time, a mask is taken to be cut
# off by an occlusion or the frame edge, and its centre is not used for motion.
# The typical area is the median over nearby observations, so that an object
# that shrinks steadily as it moves away is not mistaken for a hidden one.
_MIN_AREA_SHARE = 0.5
_TYPICAL_AREA_SPAN = 4
# Objects whose typical area is below this share of the frame are too small for
# their size to be a useful unit of distance; only percentages are given for them.
_MIN_BODY_AREA_SHARE = 0.001
# Motion over a stretch of time is reported only if at least this share of the
# track's masks in it are whole; otherwise it is said to be unknown, since a
# figure from the few whole masks left would be unreliable.
_MIN_WHOLE_SHARE = 0.5
# Number of observations whose median gives a robust position.
_SMOOTHING = 3


@dataclass(frozen=True)
class Observation:
    """One track on one frame."""

    frame_index: int
    # Centre of the mask, in image and in scene coordinates.
    image_center: tuple[float, float]
    scene_center: tuple[float, float]
    # Area of the mask in pixels, in image and in scene coordinates.
    image_area: float
    scene_area: float
    # Bounding box (x0, y0, x1, y1) in image coordinates.
    box: tuple[float, float, float, float]
    # Whether the mask touches the edge of the frame, and so may be cut off by it.
    at_edge: bool


@dataclass
class _Track:
    observations: list[Observation] = field(default_factory=list)


@dataclass(frozen=True)
class TrackFacts:
    """What is known about one track at a given frame."""

    track_id: int
    first_frame: int
    last_frame: int
    # Frames on which it was visible, out of those since it was first seen.
    frames_visible: int
    frames_since_first: int
    visible_now: bool
    # Where it is on the current frame, as fractions of the frame's width and
    # height, and its share of the frame's area. None if it is not visible.
    position: tuple[float, float] | None
    area_share: float | None
    # Bottom edge of its box, as a fraction of the frame height.
    bottom: float | None
    # Motion over the recent window, in scene coordinates: displacement as a
    # fraction of the frame width (x to the right, y downwards), and in body
    # lengths. None if it was not seen often enough to tell.
    recent_frames: int
    recent_shift: tuple[float, float] | None
    recent_shift_bodies: float | None
    # Ratio of its size now to its size at the start of the window.
    recent_growth: float | None
    # Length of the path it has travelled since first seen, as a fraction of
    # the frame width and in body lengths.
    path: float | None
    path_bodies: float | None


class TrackArchive:
    """Records every track's position and size on every frame of a stream."""

    def __init__(self, window: int = 16, path_stride: int = 4):
        """
        Args:
            window: number of frames over which recent motion is measured.
            path_stride: frames between the positions joined to measure the
                length of a path; larger values smooth out jitter of the masks.
        """
        self.window = window
        self.path_stride = path_stride
        self.frame_size: tuple[int, int] | None = None  # (width, height)
        self.frame_index = -1
        self._tracks: dict[int, _Track] = {}
        # Maps scene coordinates (the first frame) to the current frame.
        self._to_current = np.eye(3)
        self._unreliable_camera_frames: list[int] = []

    @property
    def track_ids(self) -> list[int]:
        return sorted(self._tracks)

    def update(self, instances: FrameInstances, camera: CameraMotion) -> None:
        """Record the instances of the next frame and the camera's motion to it."""
        height, width = instances.masks.shape[1:] if len(instances.masks) else (None, None)
        if self.frame_size is None and height is not None:
            self.frame_size = (width, height)
        self.frame_index = instances.frame_index

        motion = np.vstack([camera.matrix, [0.0, 0.0, 1.0]])
        self._to_current = motion @ self._to_current
        if not camera.reliable:
            self._unreliable_camera_frames.append(instances.frame_index)
        to_scene = np.linalg.inv(self._to_current)
        zoom = np.sqrt(abs(np.linalg.det(self._to_current[:2, :2])))

        for track_id, mask in zip(instances.track_ids, instances.masks):
            observation = _observe(instances.frame_index, mask, to_scene, zoom)
            if observation is not None:
                self._tracks.setdefault(int(track_id), _Track()).observations.append(observation)

    def camera_shift(self) -> tuple[float, float]:
        """How far the view has moved since the first frame, as fractions of the frame width.

        Positive x means the camera turned right, so that the scene moved left
        on screen.
        """
        if self.frame_size is None:
            return 0.0, 0.0
        origin = np.linalg.inv(self._to_current) @ np.array(
            [self.frame_size[0] / 2, self.frame_size[1] / 2, 1.0]
        )
        width = self.frame_size[0]
        return (origin[0] - width / 2) / width, (origin[1] - self.frame_size[1] / 2) / width

    def camera_zoom(self) -> float:
        """How much the camera has zoomed in since the first frame (below 1: zoomed out)."""
        return float(np.sqrt(abs(np.linalg.det(self._to_current[:2, :2]))))

    def unreliable_camera_frames(self, since: int = 0) -> int:
        """Number of frames from `since` on whose camera motion could not be estimated."""
        return sum(index >= since for index in self._unreliable_camera_frames)

    def trail(self, track_id: int, frames: int | None = None) -> np.ndarray:
        """Recent scene positions of a track, drawn in the coordinates of the current frame.

        An object that stood still has a trail of one point, however the camera moved.

        Returns:
            (N, 2) array of points, oldest first.
        """
        observations = self._usable(track_id)
        if frames is not None:
            observations = [o for o in observations if o.frame_index > self.frame_index - frames]
        if not observations:
            return np.zeros((0, 2))
        scene = np.array([[*o.scene_center, 1.0] for o in observations])
        return (scene @ self._to_current.T)[:, :2]

    def facts(self, track_id: int) -> TrackFacts:
        """What is known about a track up to the current frame."""
        observations = self._tracks[track_id].observations
        width, height = self.frame_size
        now = self.frame_index
        latest = observations[-1]
        visible_now = latest.frame_index == now
        first = observations[0].frame_index

        usable = self._usable(track_id)
        typical_area = np.median([o.scene_area for o in observations])
        body = np.sqrt(typical_area)
        measurable_size = typical_area >= _MIN_BODY_AREA_SHARE * width * height

        recent = [o for o in usable if o.frame_index > now - self.window]
        seen_recently = sum(o.frame_index > now - self.window for o in observations)
        shift = shift_bodies = growth = None
        recent_frames = 0
        # Recent motion is reported only for a track seen whole on several frames
        # of the window, including its second half.
        if (
            len(recent) >= max(_SMOOTHING, _MIN_WHOLE_SHARE * seen_recently)
            and recent[-1].frame_index > now - self.window // 2
        ):
            start, end = _median_center(recent[:_SMOOTHING]), _median_center(recent[-_SMOOTHING:])
            delta = np.subtract(end, start)
            shift = (float(delta[0] / width), float(delta[1] / width))
            # Its size over the window, which may differ from its size over all time.
            recent_body = np.sqrt(np.median([o.scene_area for o in recent]))
            if measurable_size:
                shift_bodies = float(np.hypot(*delta) / recent_body)
            growth = float(
                np.median([o.scene_area for o in recent[-_SMOOTHING:]])
                / np.median([o.scene_area for o in recent[:_SMOOTHING]])
            )
            recent_frames = recent[-1].frame_index - recent[0].frame_index

        path = path_bodies = None
        if len(usable) >= max(2, _MIN_WHOLE_SHARE * len(observations)):
            length = _path_length(usable, self.path_stride)
            path = float(length / width)
            path_bodies = float(length / body) if measurable_size else None

        return TrackFacts(
            track_id=track_id,
            first_frame=first,
            last_frame=latest.frame_index,
            frames_visible=len(observations),
            frames_since_first=now - first + 1,
            visible_now=visible_now,
            position=(
                (latest.image_center[0] / width, latest.image_center[1] / height)
                if visible_now
                else None
            ),
            area_share=latest.image_area / (width * height) if visible_now else None,
            bottom=latest.box[3] / height if visible_now else None,
            recent_frames=recent_frames,
            recent_shift=shift,
            recent_shift_bodies=shift_bodies,
            recent_growth=growth,
            path=path,
            path_bodies=path_bodies,
        )

    def _usable(self, track_id: int) -> list[Observation]:
        """Observations whose mask is whole enough for its centre to track the object.

        A mask that touches the frame edge, or is much smaller than the same
        track's masks around it, is taken to be cut off, by the edge or by an
        occlusion: its centre moves with the cut, not with the object.
        """
        observations = self._tracks[track_id].observations
        areas = np.array([o.scene_area for o in observations])
        usable = []
        for k, observation in enumerate(observations):
            nearby = areas[max(0, k - _TYPICAL_AREA_SPAN) : k + _TYPICAL_AREA_SPAN + 1]
            whole = observation.scene_area >= _MIN_AREA_SHARE * np.median(nearby)
            if whole and not observation.at_edge:
                usable.append(observation)
        return usable


def describe(archive: TrackArchive, track_ids: list[int]) -> str:
    """The facts about the given tracks, as text for a language model.

    Tracks never seen are left out.
    """
    track_ids = [t for t in track_ids if t in archive.track_ids]
    if not track_ids or archive.frame_size is None:
        return ""
    facts = [archive.facts(t) for t in track_ids]
    window = archive.window

    header = (
        f"Measurements of the numbered objects, from all frames up to the current one "
        f"(frame {archive.frame_index}). Motion is measured relative to the scene: the "
        f"camera's own movement has been subtracted. Distances are given as a percentage "
        f"of the frame width and in body lengths (multiples of the object's own size)."
    )
    lines = [header, _describe_camera(archive)]
    for fact in facts:
        lines.append(_describe_track(fact, window))

    comparisons = _describe_comparisons(facts, window)
    if comparisons:
        lines.append("Comparisons:")
        lines.extend(comparisons)
    return "\n".join(line for line in lines if line)


def _describe_camera(archive: TrackArchive) -> str:
    dx, dy = archive.camera_shift()
    turns = []
    if abs(dx) >= 0.05:
        turns.append(f"{'right' if dx > 0 else 'left'} by about {abs(dx):.0%}")
    if abs(dy) >= 0.05:
        turns.append(f"{'down' if dy > 0 else 'up'} by about {abs(dy):.0%}")
    sentences = []
    if turns:
        sentences.append(
            "Since the first frame the camera has turned "
            + " and ".join(turns)
            + " of the frame width."
        )
    zoom = archive.camera_zoom()
    if abs(np.log(zoom)) >= np.log(1.1):
        sentences.append(
            f"It has zoomed {'in' if zoom > 1 else 'out'} by a factor of {max(zoom, 1 / zoom):.1f}."
        )
    if not sentences:
        sentences.append("The camera has stayed roughly still.")
    if archive.unreliable_camera_frames() > (archive.frame_index + 1) / 4:
        sentences.append(
            "Its motion could not be measured on many frames, so the motion figures are rough."
        )
    return " ".join(sentences)


def _describe_track(fact: TrackFacts, window: int) -> str:
    seen = (
        f"first seen at frame {fact.first_frame}, visible on {fact.frames_visible} of the "
        f"{fact.frames_since_first} frames since"
    )
    if fact.visible_now:
        where = f"{_place(fact.position)}, covering {_percent(fact.area_share)} of the frame"
        head = f"- Object {fact.track_id}: {seen}; now {where}."
    else:
        head = f"- Object {fact.track_id}: {seen}; not visible now (last seen at frame {fact.last_frame})."

    details = []
    if fact.recent_shift is not None:
        details.append(
            f"Over the last {window} frames: {_movement(fact.recent_shift, fact.recent_shift_bodies)}"
            f"{_growth(fact.recent_growth)}."
        )
    if fact.path is not None:
        bodies = "" if fact.path_bodies is None else f" ({fact.path_bodies:.1f} body lengths)"
        details.append(
            f"Since first seen: travelled {_percent(fact.path)} of the frame width{bodies} in total."
        )
    elif fact.frames_visible >= 3:
        details.append(
            "Its motion could not be measured: it was cut off by the frame edge or hidden."
        )
    return " ".join([head, *details])


def _describe_comparisons(facts: list[TrackFacts], window: int) -> list[str]:
    if len(facts) < 2:
        return []
    lines = []
    moving = [f for f in facts if f.recent_shift is not None]
    if len(moving) >= 2:
        ranked = sorted(moving, key=lambda f: -np.hypot(*f.recent_shift))
        lines.append(
            f"- Moved farthest over the last {window} frames: "
            + ", ".join(f"{f.track_id} ({_percent(np.hypot(*f.recent_shift))})" for f in ranked)
        )
    travelled = [f for f in facts if f.path is not None]
    if len(travelled) >= 2:
        ranked = sorted(travelled, key=lambda f: -f.path)
        lines.append(
            "- Travelled farthest since first seen: "
            + ", ".join(f"{f.track_id} ({_percent(f.path)})" for f in ranked)
        )
    visible = [f for f in facts if f.visible_now]
    if len(visible) >= 2:
        lines.append(
            "- Left to right now: "
            + ", ".join(str(f.track_id) for f in sorted(visible, key=lambda f: f.position[0]))
        )
        lines.append(
            "- Lowest in the frame now (often the nearest to the camera) first: "
            + ", ".join(str(f.track_id) for f in sorted(visible, key=lambda f: -f.bottom))
        )
        lines.append(
            "- Largest on screen now first: "
            + ", ".join(str(f.track_id) for f in sorted(visible, key=lambda f: -f.area_share))
        )
    lines.append(
        "- Visible the longest first: "
        + ", ".join(
            f"{f.track_id} ({f.frames_visible} frames)"
            for f in sorted(facts, key=lambda f: -f.frames_visible)
        )
    )
    return lines


def _movement(shift: tuple[float, float], bodies: float | None) -> str:
    dx, dy = shift
    distance = np.hypot(dx, dy)
    if distance < 0.02 and (bodies is None or bodies < 0.25):
        return "stayed nearly still"
    directions = []
    for value, positive, negative in ((dx, "right", "left"), (dy, "down", "up")):
        if abs(value) >= 0.4 * distance:
            directions.append(positive if value > 0 else negative)
    size = "" if bodies is None else f" ({bodies:.1f} body lengths)"
    return f"moved {' and '.join(directions)} by {_percent(distance)} of the frame width{size}"


def _growth(growth: float | None) -> str:
    if growth is None or abs(np.log(growth)) < np.log(1.2):
        return ""
    return f", and its size {'grew' if growth > 1 else 'shrank'} by a factor of {max(growth, 1 / growth):.1f}"


def _place(position: tuple[float, float]) -> str:
    x, y = position
    horizontal = "left" if x < 1 / 3 else "right" if x > 2 / 3 else "centre"
    vertical = "top" if y < 1 / 3 else "bottom" if y > 2 / 3 else "middle"
    if horizontal == "centre" and vertical == "middle":
        return "in the centre"
    if horizontal == "centre":
        return f"at the {vertical} centre"
    return f"at the {vertical} {horizontal}"


def _percent(value: float) -> str:
    return f"{value:.0%}" if value >= 0.01 else "<1%"


def _observe(
    frame_index: int, mask: np.ndarray, to_scene: np.ndarray, zoom: float
) -> Observation | None:
    moments = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    area = moments["m00"]
    if area == 0:
        return None
    center = (moments["m10"] / area, moments["m01"] / area)
    scene = to_scene @ np.array([center[0], center[1], 1.0])
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    height, width = mask.shape
    return Observation(
        frame_index=frame_index,
        image_center=(float(center[0]), float(center[1])),
        scene_center=(float(scene[0]), float(scene[1])),
        image_area=float(area),
        scene_area=float(area / zoom**2),
        box=(float(x), float(y), float(x + w), float(y + h)),
        at_edge=x <= 0 or y <= 0 or x + w >= width or y + h >= height,
    )


def _median_center(observations: list[Observation]) -> tuple[float, float]:
    centers = np.array([o.scene_center for o in observations])
    return tuple(np.median(centers, axis=0))


def _path_length(observations: list[Observation], stride: int) -> float:
    """Length of the path through positions sampled every `stride` frames."""
    points = []
    next_frame = observations[0].frame_index
    for k, observation in enumerate(observations):
        if observation.frame_index >= next_frame or k == len(observations) - 1:
            window = observations[max(0, k - _SMOOTHING // 2) : k + _SMOOTHING // 2 + 1]
            points.append(_median_center(window))
            next_frame = observation.frame_index + stride
    if len(points) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(np.array(points), axis=0), axis=1)))
