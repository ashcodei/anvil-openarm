#!/usr/bin/env python3
"""Standalone Rerun viewer for LeRobot v3.0 datasets.

Reads parquet + video files directly — lightweight, no PyTorch needed.

Usage:
  python view_dataset.py                          # view episode 0
  python view_dataset.py --episode 2              # view episode 2
  python view_dataset.py --dataset ./data/my_ds   # custom dataset path
  python view_dataset.py --list                   # list episodes
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

DEFAULT_DATASET = Path(__file__).parent / "data" / "anvil_openarm"


def load_episode_frames(dataset_root: Path, episode_index: int):
    """Load state/action frames for a specific episode from data parquet."""
    data_dir = dataset_root / "data"
    if not data_dir.exists():
        return []

    frames = []
    for pq_file in sorted(data_dir.rglob("*.parquet")):
        try:
            table = pq.read_table(str(pq_file))
        except Exception as e:
            logger.warning(f"Skipping corrupted parquet {pq_file}: {e}")
            continue

        if "episode_index" not in table.column_names:
            continue

        import pyarrow as pa
        ep_col = table.column("episode_index")
        mask = [ep_col[i].as_py() == episode_index for i in range(len(ep_col))]
        if not any(mask):
            continue

        filtered = table.filter(pa.array(mask))
        for i in range(filtered.num_rows):
            row = {}
            for col_name in filtered.column_names:
                row[col_name] = filtered.column(col_name)[i].as_py()
            frames.append(row)

    frames.sort(key=lambda f: f.get("frame_index", f.get("index", 0)))
    return frames


def get_episode_video_info(dataset_root: Path, episode_index: int):
    """Get video timestamp ranges for an episode from episodes metadata."""
    ep_dir = dataset_root / "meta" / "episodes"
    if not ep_dir.exists():
        return {}

    video_info = {}
    for pq_file in sorted(ep_dir.rglob("*.parquet")):
        try:
            table = pq.read_table(str(pq_file))
        except Exception:
            continue

        for i in range(table.num_rows):
            if table.column("episode_index")[i].as_py() != episode_index:
                continue

            # Extract video info for each camera
            for col in table.column_names:
                if col.startswith("videos/") and col.endswith("/from_timestamp"):
                    cam_key = col.replace("videos/", "").replace("/from_timestamp", "")
                    chunk_col = f"videos/{cam_key}/chunk_index"
                    file_col = f"videos/{cam_key}/file_index"
                    to_col = f"videos/{cam_key}/to_timestamp"

                    video_info[cam_key] = {
                        "from_ts": table.column(col)[i].as_py(),
                        "to_ts": table.column(to_col)[i].as_py(),
                        "chunk": table.column(chunk_col)[i].as_py(),
                        "file": table.column(file_col)[i].as_py(),
                    }
            break

    return video_info


def decode_video_segment(video_path: Path, from_ts: float, to_ts: float, fps: int):
    """Decode a time segment of a video file using PyAV."""
    import av

    frames = []
    try:
        container = av.open(str(video_path))
        stream = container.streams.video[0]

        # Seek to just before the start timestamp
        start_pts = int(from_ts / stream.time_base)
        container.seek(start_pts, stream=stream)

        for frame in container.decode(video=0):
            t = float(frame.pts * stream.time_base)
            if t < from_ts - 0.001:
                continue
            if t >= to_ts + 0.001:
                break
            img = frame.to_ndarray(format="rgb24")
            frames.append(img)

        container.close()
    except Exception as e:
        logger.error(f"Error decoding video {video_path}: {e}")

    return frames


def get_episode_info(dataset_root: Path):
    """List available episodes."""
    ep_dir = dataset_root / "meta" / "episodes"
    episodes = []
    if ep_dir.exists():
        for pq_file in sorted(ep_dir.rglob("*.parquet")):
            try:
                table = pq.read_table(str(pq_file))
                for i in range(table.num_rows):
                    ep = {}
                    for col in ["episode_index", "tasks", "length"]:
                        if col in table.column_names:
                            ep[col] = table.column(col)[i].as_py()
                    episodes.append(ep)
            except Exception as e:
                logger.warning(f"Error reading {pq_file}: {e}")
    return episodes


def visualize(dataset_root: Path, episode_index: int):
    """Visualize a dataset episode in Rerun."""
    import rerun as rr

    info_path = dataset_root / "meta" / "info.json"
    fps = 30
    if info_path.exists():
        with open(info_path) as f:
            info = json.load(f)
        fps = info.get("fps", 30)

    # List episodes
    episodes = get_episode_info(dataset_root)
    if episodes:
        print(f"Available episodes: {[e.get('episode_index', '?') for e in episodes]}")

    # Load frame data (state/action)
    print(f"Loading episode {episode_index} frame data...")
    frames = load_episode_frames(dataset_root, episode_index)
    print(f"  {len(frames)} frames")

    # Get video timestamp info
    video_info = get_episode_video_info(dataset_root, episode_index)
    print(f"  {len(video_info)} camera streams")

    # Load video frames for each camera
    video_frames = {}
    for cam_key, vinfo in video_info.items():
        video_path = (
            dataset_root / "videos" / cam_key / f"chunk-{vinfo['chunk']:03d}" / f"file-{vinfo['file']:03d}.mp4"
        )
        if not video_path.exists():
            print(f"  Video not found: {video_path}")
            continue
        print(f"  Decoding {cam_key}: {video_path.name} [{vinfo['from_ts']:.1f}s - {vinfo['to_ts']:.1f}s]")
        video_frames[cam_key] = decode_video_segment(video_path, vinfo["from_ts"], vinfo["to_ts"], fps)
        print(f"    {len(video_frames[cam_key])} video frames")

    num_frames = max(
        len(frames),
        max((len(v) for v in video_frames.values()), default=0),
    )

    if num_frames == 0:
        print(f"No data found for episode {episode_index}")
        return

    duration_s = num_frames / fps
    print(f"Visualizing {num_frames} frames ({duration_s:.1f}s at {fps} FPS)")
    print("Opening Rerun viewer...")

    rr.init(f"anvil_episode_{episode_index}", spawn=True)

    for i in range(num_frames):
        t = i / fps
        rr.set_time("frame_idx", sequence=i)
        rr.set_time("time", duration=t)

        # Joint states / actions
        if i < len(frames):
            frame = frames[i]

            state = frame.get("observation.state")
            if state is not None:
                if isinstance(state, list):
                    state = np.array(state, dtype=np.float32)
                rr.log("joints/state", rr.BarChart(state))

            action = frame.get("action")
            if action is not None:
                if isinstance(action, list):
                    action = np.array(action, dtype=np.float32)
                rr.log("joints/action", rr.BarChart(action))

        # Camera images from video
        for cam_key, cam_frames in video_frames.items():
            if i < len(cam_frames):
                # e.g. "observation.images.cam_waist" -> "cameras/cam_waist"
                short_name = cam_key.replace("observation.images.", "")
                rr.log(f"cameras/{short_name}", rr.Image(cam_frames[i]))

    print("Done! Rerun viewer should be open.")


def main():
    parser = argparse.ArgumentParser(description="View LeRobot dataset in Rerun")
    parser.add_argument(
        "--dataset", "-d", type=str, default=str(DEFAULT_DATASET),
        help="Path to dataset root directory",
    )
    parser.add_argument(
        "--episode", "-e", type=int, default=0,
        help="Episode index to view",
    )
    parser.add_argument(
        "--list", "-l", action="store_true",
        help="List available episodes and exit",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    dataset_root = Path(args.dataset)

    if not dataset_root.exists():
        print(f"Dataset not found at {dataset_root}")
        return

    if args.list:
        episodes = get_episode_info(dataset_root)
        if episodes:
            print(f"Dataset: {dataset_root}")
            for ep in episodes:
                idx = ep.get("episode_index", "?")
                length = ep.get("length", "?")
                tasks = ep.get("tasks", "?")
                print(f"  Episode {idx}: {length} frames, task={tasks}")
        else:
            print("No episodes found in metadata")
        return

    visualize(dataset_root, args.episode)


if __name__ == "__main__":
    main()
