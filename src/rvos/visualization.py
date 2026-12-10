"""Drawing tracked instances on video frames."""

import colorsys

import cv2
import numpy as np

from rvos.instances import FrameInstances

# Where `draw_marks` can put the number of a track.
LABEL_PLACEMENTS = ("beside", "center")


def track_color(track_id: int) -> tuple[int, int, int]:
    """A distinct RGB colour for a track id, the same on every frame."""
    hue = (track_id * 0.618033988749895) % 1.0  # golden-ratio steps spread hues evenly
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def draw_instances(frame: np.ndarray, instances: FrameInstances, alpha: float = 0.5) -> np.ndarray:
    """Overlay each instance's mask, outline and track id on an RGB frame.

    Args:
        frame: (H, W, 3) uint8 RGB image.
        instances: the instances of this frame.
        alpha: opacity of the mask fill.

    Returns:
        A new (H, W, 3) uint8 RGB image.
    """
    canvas = frame.copy()
    for track_id, mask in zip(instances.track_ids, instances.masks):
        color = np.array(track_color(int(track_id)), dtype=np.float32)
        canvas[mask] = (1 - alpha) * canvas[mask] + alpha * color

    for track_id, mask in zip(instances.track_ids, instances.masks):
        color = track_color(int(track_id))
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, contours, -1, color, thickness=2)
        ys, xs = np.nonzero(mask)
        if len(xs) > 0:
            _draw_label(canvas, str(int(track_id)), (int(xs.mean()), int(ys.mean())), color)
    return canvas


def draw_marks(
    frame: np.ndarray, instances: FrameInstances, label_placement: str = "beside"
) -> np.ndarray:
    """Outline each instance and label it with its track id, leaving it unfilled.

    Used for frames shown to a vision-language model: the outline and number
    identify each object without hiding what it looks like.

    Args:
        label_placement: "beside" puts the number just outside the object, so
            that a small object is not covered by it; "center" puts it on the
            object's centre, where it cannot be taken for a neighbour's.
    """
    if label_placement not in LABEL_PLACEMENTS:
        raise ValueError(f"label_placement must be one of {LABEL_PLACEMENTS}")
    canvas = frame.copy()
    for track_id, mask in zip(instances.track_ids, instances.masks):
        color = track_color(int(track_id))
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, contours, -1, color, thickness=2)
    # Labels are drawn after all outlines so that no outline runs over a label.
    for track_id, mask in zip(instances.track_ids, instances.masks):
        if not mask.any():
            continue
        text, color = str(int(track_id)), track_color(int(track_id))
        if label_placement == "beside":
            _draw_label_beside(canvas, text, mask, color)
        else:
            ys, xs = np.nonzero(mask)
            _draw_label(canvas, text, (int(xs.mean()), int(ys.mean())), color)
    return canvas


def draw_selection(
    frame: np.ndarray, instances: FrameInstances, selected_ids: list[int], alpha: float = 0.55
) -> np.ndarray:
    """Fill the selected instances and outline every instance with its track id."""
    canvas = frame.copy()
    selected = set(selected_ids)
    for track_id, mask in zip(instances.track_ids, instances.masks):
        if int(track_id) in selected:
            color = np.array(track_color(int(track_id)), dtype=np.float32)
            canvas[mask] = (1 - alpha) * canvas[mask] + alpha * color
    return draw_marks(canvas, instances)


def draw_trails(frame: np.ndarray, trails: dict[int, np.ndarray], thickness: int = 2) -> np.ndarray:
    """Draw each track's recent path, given as points in this frame's coordinates.

    The newest point gets a dot, so that a track that did not move shows as a dot alone.
    """
    canvas = frame.copy()
    for track_id, points in trails.items():
        if len(points) == 0:
            continue
        color = track_color(int(track_id))
        polyline = np.round(points).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [polyline], isClosed=False, color=color, thickness=thickness)
        cv2.circle(canvas, tuple(int(v) for v in polyline[-1, 0]), 2 * thickness + 1, color, -1)
    return canvas


def draw_outline(
    frame: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], thickness: int = 2
) -> np.ndarray:
    """Draw the outline of a boolean mask on an RGB frame."""
    canvas = frame.copy()
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(canvas, contours, -1, color, thickness=thickness)
    return canvas


def add_caption(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    """Stack a black banner with the given lines of text on top of an RGB frame."""
    width = frame.shape[1]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = width / 1400
    thickness = max(1, round(scale * 2))
    line_height = round(40 * scale)
    banner = np.zeros((line_height * len(lines) + round(16 * scale), width, 3), dtype=np.uint8)
    for row, line in enumerate(lines):
        position = (round(12 * scale), line_height * (row + 1))
        cv2.putText(banner, line, position, font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return np.vstack([banner, frame])


def _draw_label(canvas: np.ndarray, text: str, center: tuple[int, int], color) -> None:
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
    (width, height), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y = center[0] - width // 2, center[1] + height // 2
    cv2.rectangle(canvas, (x - 4, y - height - 4), (x + width + 4, y + 4), (0, 0, 0), -1)
    cv2.putText(canvas, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _draw_label_beside(canvas: np.ndarray, text: str, mask: np.ndarray, color) -> None:
    """Draw a label just above a mask's bounding box, or below it if there is no room."""
    font, scale, thickness, margin = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2, 3
    (width, height), _ = cv2.getTextSize(text, font, scale, thickness)
    ys, xs = np.nonzero(mask)
    box_height = height + 2 * margin

    left = int(np.clip(xs.mean() - width / 2, margin, canvas.shape[1] - width - margin))
    top = ys.min() - box_height - 2
    if top < 0:
        top = min(ys.max() + 2, canvas.shape[0] - box_height)

    cv2.rectangle(
        canvas, (left - margin, top), (left + width + margin, top + box_height), (0, 0, 0), -1
    )
    position = (left, top + margin + height)
    cv2.putText(canvas, text, position, font, scale, color, thickness, cv2.LINE_AA)
