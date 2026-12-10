"""Track every instance of a noun phrase and print what the track archive says about them.

Used to check the archive's facts against the video by eye. Writes, to the
output directory:

- `overlay.mp4`: every track's mask and id, with its path over the archive's
  window drawn in scene coordinates, so that an object that stands still while
  the camera moves shows as a dot;
- `descriptions.txt`: the text the archive gives every few frames.

Example:
    python scripts/describe_tracks.py \
        --video data/mevis/valid_u/JPEGImages/329909730c21 \
        --phrase airplane --output outputs/archive_check/329909730c21_airplane
"""

import argparse
from pathlib import Path

import numpy as np

from rvos.archive import TrackArchive, describe
from rvos.camera import CameraMotionEstimator
from rvos.sam3_model import build_sam3_instance_model
from rvos.streaming import InstanceTracker
from rvos.video_io import VideoWriter, iter_frames
from rvos.visualization import add_caption, draw_instances, draw_trails


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", required=True, help="video file or directory of frames")
    parser.add_argument("--phrase", required=True, help="short noun phrase, e.g. 'dog'")
    parser.add_argument("--output", required=True, help="directory for the results")
    parser.add_argument("--checkpoint", default="checkpoints/sam3.pt")
    parser.add_argument("--every", type=int, default=8, help="frames between two descriptions")
    parser.add_argument("--window", type=int, default=16, help="frames of recent motion")
    parser.add_argument("--fps", type=float, default=6.0, help="frame rate of the overlay video")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    tracker = InstanceTracker(build_sam3_instance_model(args.checkpoint), args.phrase)
    camera = CameraMotionEstimator()
    archive = TrackArchive(window=args.window)

    descriptions = []
    with VideoWriter(output_dir / "overlay.mp4", fps=args.fps) as writer:
        for frame in iter_frames(args.video):
            image = np.asarray(frame)
            instances = tracker.step(frame)
            motion = camera.step(image, instances.masks)
            archive.update(instances, motion)

            trails = {t: archive.trail(t, args.window) for t in archive.track_ids}
            drawn = draw_trails(draw_instances(image, instances), trails)
            dx, dy = archive.camera_shift()
            caption = (
                f"frame {instances.frame_index} | camera shift since start: "
                f"x {dx:+.0%}, y {dy:+.0%} of width, zoom {archive.camera_zoom():.2f}"
                f"{'' if motion.reliable else ' | camera motion unknown on this frame'}"
            )
            writer.write(add_caption(drawn, [caption]))

            if instances.frame_index % args.every == 0:
                text = describe(archive, archive.track_ids)
                descriptions.append(f"=== frame {instances.frame_index}\n{text}\n")
                print(descriptions[-1], flush=True)

    (output_dir / "descriptions.txt").write_text("\n".join(descriptions))


if __name__ == "__main__":
    main()
