"""Estimating how the camera moved between consecutive frames.

Objects that move on screen do so for two reasons: they move in the scene, or
the camera moves. To tell the two apart, the camera's motion is estimated from
the background alone: corner points are picked outside every tracked object,
followed into the next frame with optical flow, and a similarity transform
(translation, rotation and uniform scale) is fitted to them with RANSAC.

This is only an approximation. A similarity transform describes a camera that
pans, tilts, rolls or zooms in front of a distant scene; it does not describe
the parallax of a camera that moves through a deep scene.
"""

from dataclasses import dataclass

import cv2
import numpy as np

IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


@dataclass(frozen=True)
class CameraMotion:
    """The motion of the camera from the previous frame to the current one."""

    # (2, 3) similarity transform mapping pixel coordinates of the previous
    # frame to those of the current frame. The identity if it is unknown.
    matrix: np.ndarray
    # Number of background points that agree with the transform.
    inliers: int
    # Whether there were enough such points to trust the transform.
    reliable: bool

    @property
    def scale(self) -> float:
        """Zoom factor: above 1 if the camera zoomed in."""
        return float(np.hypot(self.matrix[0, 0], self.matrix[1, 0]))


STILL = CameraMotion(matrix=IDENTITY, inliers=0, reliable=True)


class CameraMotionEstimator:
    """Estimates the camera's motion between consecutive frames of a stream."""

    def __init__(
        self,
        max_side: int = 640,
        max_points: int = 400,
        min_inliers: int = 20,
        object_margin: int = 8,
    ):
        """
        Args:
            max_side: frames are shrunk so that their longer side is at most
                this many pixels before points are picked and followed.
            max_points: most background points to follow.
            min_inliers: fewest agreeing points for the estimate to be trusted.
            object_margin: pixels, at the shrunk size, by which tracked objects
                are grown before being excluded from the background.
        """
        self.max_side = max_side
        self.max_points = max_points
        self.min_inliers = min_inliers
        self.object_margin = object_margin
        self._previous: tuple[np.ndarray, np.ndarray] | None = None
        self._scale = 1.0

    def step(self, frame: np.ndarray, object_masks: np.ndarray) -> CameraMotion:
        """Return the camera's motion from the previous frame to this one.

        Args:
            frame: (H, W, 3) uint8 RGB image.
            object_masks: (K, H, W) boolean masks of the tracked objects on this
                frame, which are not part of the background.

        Returns:
            The motion; `STILL` for the first frame. An unreliable estimate has
            the identity as its matrix.
        """
        gray, background = self._prepare(frame, object_masks)
        previous = self._previous
        self._previous = (gray, background)
        if previous is None:
            return STILL

        matrix, inliers = self._estimate(previous[0], previous[1], gray)
        if matrix is None or inliers < self.min_inliers:
            return CameraMotion(matrix=IDENTITY, inliers=inliers, reliable=False)
        # Back from the shrunk size to pixels of the full frame.
        matrix = matrix.copy()
        matrix[:, 2] /= self._scale
        return CameraMotion(matrix=matrix, inliers=inliers, reliable=True)

    def _prepare(self, frame: np.ndarray, object_masks: np.ndarray) -> tuple:
        height, width = frame.shape[:2]
        self._scale = min(1.0, self.max_side / max(height, width))
        size = (round(width * self._scale), round(height * self._scale))
        gray = cv2.cvtColor(
            cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY
        )

        objects = np.zeros((height, width), dtype=np.uint8)
        if len(object_masks):
            objects[np.any(object_masks, axis=0)] = 1
        objects = cv2.resize(objects, size, interpolation=cv2.INTER_NEAREST)
        if self.object_margin > 0:
            kernel = np.ones((2 * self.object_margin + 1,) * 2, dtype=np.uint8)
            objects = cv2.dilate(objects, kernel)
        background = (objects == 0).astype(np.uint8) * 255
        return gray, background

    def _estimate(self, previous: np.ndarray, background: np.ndarray, current: np.ndarray):
        points = cv2.goodFeaturesToTrack(
            previous,
            maxCorners=self.max_points,
            qualityLevel=0.01,
            minDistance=8,
            mask=background,
        )
        if points is None or len(points) < self.min_inliers:
            return None, 0 if points is None else len(points)

        forward, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
        backward, status_back, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None)
        # Keep points that come back to where they started: the others were lost.
        round_trip = np.linalg.norm((backward - points).reshape(-1, 2), axis=1)
        keep = (status.ravel() == 1) & (status_back.ravel() == 1) & (round_trip < 1.0)
        if keep.sum() < self.min_inliers:
            return None, int(keep.sum())

        matrix, inlier_flags = cv2.estimateAffinePartial2D(
            points[keep], forward[keep], method=cv2.RANSAC, ransacReprojThreshold=1.5
        )
        if matrix is None:
            return None, 0
        return matrix, int(inlier_flags.sum())
