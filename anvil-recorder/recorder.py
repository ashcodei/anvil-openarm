"""Recording engine — captures frames at RECORD_FPS with streaming write."""

import threading
import time
import logging
from dataclasses import dataclass, field
from enum import Enum

from config import RECORD_FPS, MAX_EPISODE_SECONDS

logger = logging.getLogger(__name__)


class RecorderState(Enum):
    IDLE = "idle"
    RECORDING = "recording"
    FINALIZING = "finalizing"


@dataclass
class Frame:
    index: int
    episode_index: int
    frame_index: int
    timestamp: float
    state: list
    action: list
    task_index: int
    images: dict = field(default_factory=dict)


class Recorder:
    """30Hz frame assembly loop with streaming write to disk."""

    def __init__(self, ros_bridge):
        self.ros = ros_bridge
        self.state = RecorderState.IDLE
        self._lock = threading.Lock()

        self.global_frame_index = 0
        self.episode_count = 0

        self._episode_start_time = 0.0
        self._current_task = ""
        self._current_task_index = 0
        self._current_topics = []
        self._current_frame_count = 0
        self._stop_event = threading.Event()
        self._thread = None

        # Writer reference (set by run.py)
        self._writer = None

    def set_writer(self, writer):
        """Set the LeRobotWriter for streaming writes."""
        self._writer = writer

    def set_counters(self, global_frame_index: int, episode_count: int):
        self.global_frame_index = global_frame_index
        self.episode_count = episode_count

    def start(self, task: str, task_index: int, topics: list = None):
        """Start recording an episode with streaming write."""
        with self._lock:
            if self.state != RecorderState.IDLE:
                raise RuntimeError(
                    f"Cannot start recording in state {self.state.value}"
                )
            self.state = RecorderState.RECORDING

        self._current_task = task
        self._current_task_index = task_index
        self._current_topics = topics or []
        self._current_frame_count = 0
        self._episode_start_time = time.monotonic()
        self._stop_event.clear()

        # Open video writers
        if self._writer:
            self._writer.start_episode(self.episode_count)

        self.ros.start_recording()

        self._thread = threading.Thread(
            target=self._record_loop, daemon=True
        )
        self._thread.start()
        logger.info(
            f"Started recording episode {self.episode_count} "
            f"task='{task}' topics={self._current_topics}"
        )

    def stop(self):
        """Stop recording and finalize."""
        with self._lock:
            if self.state != RecorderState.RECORDING:
                return None
            self.state = RecorderState.FINALIZING

        self._stop_event.set()
        self.ros.stop_recording()

        if self._thread:
            self._thread.join(timeout=5)

        episode_idx = self.episode_count
        num_frames = self._current_frame_count
        task = self._current_task
        task_index = self._current_task_index

        # Finalize — just closes video containers + writes parquet/meta
        # Videos are already on disk, so this is fast
        if self._writer and num_frames > 0:
            self._writer.finish_episode(task, task_index)

        self.episode_count += 1
        self._current_frame_count = 0

        with self._lock:
            self.state = RecorderState.IDLE

        logger.info(
            f"Stopped recording episode {episode_idx}: "
            f"{num_frames} frames"
        )

        return episode_idx, num_frames

    def discard(self):
        """Stop and discard the current episode."""
        with self._lock:
            if self.state != RecorderState.RECORDING:
                return
            self.state = RecorderState.FINALIZING

        self._stop_event.set()
        self.ros.stop_recording()

        if self._thread:
            self._thread.join(timeout=5)

        if self._writer:
            self._writer.discard_episode()

        self._current_frame_count = 0

        with self._lock:
            self.state = RecorderState.IDLE

        logger.info("Discarded current recording")

    def _record_loop(self):
        """Main 30Hz capture loop — writes frames to disk as they come."""
        interval = 1.0 / RECORD_FPS
        frame_idx = 0
        max_frames = MAX_EPISODE_SECONDS * RECORD_FPS
        topics = self._current_topics

        cam_topic_map = {
            "cam_waist": "/cam_waist/image_raw/compressed",
            "cam_chest": "/cam_chest/image_raw/compressed",
            "cam_wrist_l": "/cam_wrist_l/image_raw/compressed",
            "cam_wrist_r": "/cam_wrist_r/image_raw/compressed",
        }

        while not self._stop_event.is_set():
            loop_start = time.monotonic()

            snapshot = self.ros.snapshot_frame()
            timestamp = loop_start - self._episode_start_time

            # Filter by selected topics
            state = snapshot["state"] if (
                not topics or "/joint_states" in topics
            ) else [0.0] * 16

            action = snapshot["action"] if (
                not topics
                or "/follower_l_forward_position_controller/commands" in topics
                or "/follower_r_forward_position_controller/commands" in topics
            ) else [0.0] * 16

            images = {}
            for cam_name, topic in cam_topic_map.items():
                if not topics or topic in topics:
                    if cam_name in snapshot["images"]:
                        images[cam_name] = snapshot["images"][cam_name]

            frame = Frame(
                index=self.global_frame_index,
                episode_index=self.episode_count,
                frame_index=frame_idx,
                timestamp=timestamp,
                state=state,
                action=action,
                task_index=self._current_task_index,
                images=images,
            )

            # Stream write to disk
            if self._writer:
                self._writer.write_frame(frame)

            self.global_frame_index += 1
            frame_idx += 1
            self._current_frame_count = frame_idx

            if frame_idx >= max_frames:
                logger.warning(
                    f"Episode reached max length "
                    f"({MAX_EPISODE_SECONDS}s), auto-stopping"
                )
                self._stop_event.set()
                break

            elapsed = time.monotonic() - loop_start
            sleep_time = interval - elapsed
            if sleep_time > 0:
                self._stop_event.wait(sleep_time)

    def get_status(self):
        return {
            "state": self.state.value,
            "episode_count": self.episode_count,
            "global_frame_index": self.global_frame_index,
            "current_task": self._current_task
            if self.state == RecorderState.RECORDING
            else None,
            "current_frames": self._current_frame_count
            if self.state == RecorderState.RECORDING
            else 0,
            "elapsed": round(
                time.monotonic() - self._episode_start_time, 1
            )
            if self.state == RecorderState.RECORDING
            else 0,
        }
