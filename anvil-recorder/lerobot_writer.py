"""LeRobot v3.0 format writer — uses LeRobotDataset API directly."""

import json
import logging
import threading
from pathlib import Path

import numpy as np
import torch

from config import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    CAM_TOPICS,
    DATA_DIR,
    JOINT_NAMES,
    RECORD_FPS,
    STATE_DIM,
    ACTION_DIM,
)

logger = logging.getLogger(__name__)

CAM_NAMES = list(CAM_TOPICS.keys())


def _build_features():
    """Build the features dict for LeRobotDataset.create()."""
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (STATE_DIM,),
            "names": {"motors": JOINT_NAMES},
        },
        "action": {
            "dtype": "float32",
            "shape": (ACTION_DIM,),
            "names": {"motors": JOINT_NAMES},
        },
    }
    for cam in CAM_NAMES:
        features[f"observation.images.{cam}"] = {
            "dtype": "video",
            "shape": (CAMERA_HEIGHT, CAMERA_WIDTH, 3),
            "names": ["height", "width", "channel"],
        }
    return features


class LeRobotWriter:
    """Writes episodes using LeRobot's native dataset API (v3.0)."""

    def __init__(self, dataset_name: str, robot_type: str = "anvil_openarm"):
        self.dataset_name = dataset_name
        self.robot_type = robot_type
        self.root = Path(DATA_DIR) / dataset_name
        self._lock = threading.Lock()
        self._ds = None
        self._current_task = ""
        self._init_dataset()

    def _init_dataset(self):
        """Create or load the LeRobot dataset."""
        import shutil

        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        # Check if a valid v3.0 dataset exists
        tasks_parquet = self.root / "meta" / "tasks.parquet"
        info_path = self.root / "meta" / "info.json"
        is_v3 = tasks_parquet.exists() and info_path.exists()

        if is_v3:
            # Valid v3.0 dataset — try to load it
            logger.info(f"Loading existing v3.0 dataset: {self.dataset_name}")
            try:
                # Remove any empty parquet files before loading (left by writer bug)
                ep_dir = self.root / "meta" / "episodes"
                if ep_dir.exists():
                    import pyarrow.parquet as pq
                    for pf in list(ep_dir.rglob("*.parquet")):
                        try:
                            t = pq.read_table(str(pf))
                            if t.num_rows == 0:
                                pf.unlink()
                                logger.info(f"Removed empty metadata file: {pf.name}")
                        except Exception:
                            pf.unlink()
                            logger.info(f"Removed corrupt metadata file: {pf.name}")

                self._ds = LeRobotDataset(
                    repo_id=self.dataset_name,
                    root=str(self.root),
                    streaming_encoding=True,
                    vcodec="h264",
                )
                logger.info(
                    f"Loaded: {self._ds.meta.total_episodes} episodes, "
                    f"{self._ds.meta.total_frames} frames"
                )
                return
            except Exception as e:
                logger.error(f"Failed to load v3.0 dataset: {e}")
                logger.info("Dataset exists but can't be loaded. "
                            "NOT deleting — fix manually or use a new name.")
                # Still create a reference so the app doesn't crash,
                # but don't delete existing data
                self._ds = None
                return

        # No valid v3.0 dataset — clean up whatever is there
        if self.root.exists():
            logger.info(f"Removing incomplete/old dataset at {self.root}")
            shutil.rmtree(self.root)

        # Create new v3.0 dataset
        logger.info(f"Creating new v3.0 dataset: {self.dataset_name}")
        self._ds = LeRobotDataset.create(
            repo_id=self.dataset_name,
            fps=RECORD_FPS,
            root=str(self.root),
            robot_type=self.robot_type,
            features=_build_features(),
            use_videos=True,
            streaming_encoding=True,
            vcodec="h264",
        )

    @property
    def tasks(self):
        if self._ds and hasattr(self._ds.meta, 'tasks'):
            t = self._ds.meta.tasks
            if hasattr(t, 'tolist'):
                return t.tolist()
            if hasattr(t, 'to_dict'):
                return list(t.to_dict().get('task', {}).values())
            return list(t) if t is not None else []
        return []

    def get_or_create_task(self, task: str) -> int:
        """Return task_index. Tasks are managed by LeRobot internally."""
        # LeRobot handles task tracking per-frame via add_frame
        self._current_task = task
        return 0  # Index not used directly; task string is passed per frame

    def start_episode(self, episode_index: int):
        """Prepare for a new episode."""
        if self._ds is None:
            return
        # Pass episode_index explicitly so we control numbering
        # (LeRobot's default uses total_episodes which drifts after deletions)
        self._ds.episode_buffer = self._ds.create_episode_buffer(episode_index=episode_index)
        logger.info(f"Started episode {episode_index}")

    def write_frame(self, frame):
        """Write a single frame using LeRobot's add_frame API."""
        if self._ds is None:
            return

        from PIL import Image
        import io

        frame_dict = {
            "observation.state": np.array(frame.state, dtype=np.float32),
            "action": np.array(frame.action, dtype=np.float32),
            "task": self._current_task,
        }

        # Decode JPEG images to numpy arrays for LeRobot
        for cam in CAM_NAMES:
            key = f"observation.images.{cam}"
            jpeg_bytes = frame.images.get(cam)
            if jpeg_bytes:
                try:
                    img = Image.open(io.BytesIO(jpeg_bytes))
                    frame_dict[key] = np.array(img)
                except Exception as e:
                    logger.error(f"Image decode error ({cam}): {e}")
                    frame_dict[key] = np.zeros(
                        (CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8
                    )
            else:
                frame_dict[key] = np.zeros(
                    (CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8
                )

        try:
            self._ds.add_frame(frame_dict)
        except Exception as e:
            logger.error(f"add_frame error: {e}", exc_info=True)

    def finish_episode(self, task: str, task_index: int):
        """Save the episode using LeRobot's save_episode API."""
        if self._ds is None:
            return

        try:
            self._ds.save_episode()

            # Flush metadata buffer so the episode row is written to the parquet
            # file, but do NOT close the writer — closing truncates on next open.
            # The parquet file won't have a valid footer until close_writers() is
            # called (viewer, shutdown, or get_episodes).
            meta = self._ds.meta
            if hasattr(meta, '_flush_metadata_buffer'):
                meta._flush_metadata_buffer()

            logger.info(
                f"Episode saved via LeRobot API "
                f"(total: {meta.total_episodes} episodes, "
                f"{meta.total_frames} frames)"
            )
        except Exception as e:
            logger.error(f"save_episode error: {e}", exc_info=True)

    def close_writers(self):
        """Close all parquet writers so files have valid footers.

        Call before reading parquet files externally (viewer, get_episodes reload).
        After closing, the dataset is fully reloaded so LeRobot's internal state
        (writer, latest_episode, counters) is consistent with what's on disk.
        """
        if self._ds is None:
            return
        # Use LeRobot's finalize to properly close everything
        try:
            if hasattr(self._ds, 'finalize'):
                self._ds.finalize()
            else:
                if hasattr(self._ds, '_close_writer'):
                    self._ds._close_writer()
                meta = self._ds.meta
                if hasattr(meta, '_close_writer'):
                    meta._close_writer()
        except Exception as e:
            logger.warning(f"Error during writer close: {e}")
        logger.info("Closed parquet writers (files now readable)")
        # Reload dataset so internal state matches disk
        self._ds = None
        self._init_dataset()

    def discard_episode(self):
        """Discard the current in-progress episode."""
        if self._ds is None:
            return
        try:
            self._ds.clear_episode_buffer()
            logger.info("Discarded current episode")
        except Exception as e:
            logger.error(f"clear_episode_buffer error: {e}", exc_info=True)

    # --- Legacy batch API (fallback) ---

    def write_episode(self, episode_index: int, task: str,
                      task_index: int, frames: list):
        """Batch write for episodes that weren't streamed."""
        t = threading.Thread(
            target=self._write_episode_batch,
            args=(episode_index, task, task_index, frames),
            daemon=True,
        )
        t.start()
        return t

    def _write_episode_batch(self, episode_index, task, task_index, frames):
        try:
            self._current_task = task
            self.start_episode(episode_index)
            for frame in frames:
                self.write_frame(frame)
            self.finish_episode(task, task_index)
        except Exception as e:
            logger.error(f"Batch write error: {e}", exc_info=True)

    def get_counters(self):
        """Return (total_frames, episode_count) synced with the dataset on disk."""
        if self._ds is None:
            return 0, 0
        return self._ds.meta.total_frames, self._ds.meta.total_episodes

    # --- Queries ---

    def get_dataset_info(self):
        if self._ds:
            return {
                "total_episodes": self._ds.meta.total_episodes,
                "total_frames": self._ds.meta.total_frames,
                "fps": self._ds.fps,
                "robot_type": self.robot_type,
            }
        return None

    def get_episodes(self):
        """Return list of episode info dicts by reading parquet directly."""
        import pyarrow.parquet as pq

        # Close writers first so parquet files have valid footers
        self.close_writers()

        episodes = []
        ep_dir = self.root / "meta" / "episodes"
        if not ep_dir.exists():
            return episodes

        try:
            pq_files = sorted(ep_dir.rglob("*.parquet"))
            for pq_file in pq_files:
                table = pq.read_table(
                    str(pq_file),
                    columns=["episode_index", "tasks", "length"],
                )
                for i in range(table.num_rows):
                    ep = {
                        "episode_index": table.column("episode_index")[i].as_py(),
                        "tasks": table.column("tasks")[i].as_py(),
                        "length": table.column("length")[i].as_py(),
                    }
                    episodes.append(ep)
        except Exception as e:
            logger.error(f"Error reading episodes: {e}", exc_info=True)

        return episodes

    def delete_episode(self, episode_index: int):
        """Delete an episode by rewriting episode parquet without it."""
        import pyarrow.parquet as pq

        logger.info(f"Deleting episode {episode_index}")

        # Rewrite episodes parquet without this episode
        ep_dir = self.root / "meta" / "episodes"
        if ep_dir.exists():
            for pq_file in ep_dir.rglob("*.parquet"):
                table = pq.read_table(str(pq_file))
                # Filter out the deleted episode
                mask = []
                for i in range(table.num_rows):
                    mask.append(
                        table.column("episode_index")[i].as_py()
                        != episode_index
                    )
                if not all(mask):  # only rewrite if something was removed
                    import pyarrow as pa
                    filtered = table.filter(pa.array(mask))
                    pq.write_table(filtered, str(pq_file))

        # Data parquet and video files are shared across episodes
        # in v3.0 format. Orphaned frames remain but won't be
        # loaded by LeRobot since the episode metadata is removed.

        # Update info.json
        info_path = self.root / "meta" / "info.json"
        if info_path.exists():
            with open(info_path) as f:
                info = json.load(f)
            episodes = self.get_episodes()
            info["total_episodes"] = len(episodes)
            info["total_frames"] = sum(e.get("length", 0) for e in episodes)
            with open(info_path, "w") as f:
                json.dump(info, f, indent=2)

        # Reload the dataset so LeRobot's internal state matches disk
        try:
            self._ds = None
            self._init_dataset()
            logger.info(f"Episode {episode_index} deleted — dataset reloaded")
        except Exception as e:
            logger.error(f"Failed to reload dataset after delete: {e}", exc_info=True)
            logger.info(f"Episode {episode_index} deleted (reload failed, restart recommended)")
