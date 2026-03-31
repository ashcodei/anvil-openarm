"""FastAPI application — API routes and WebSocket endpoints."""

import asyncio
import json
import logging
import os
import shutil
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import (
    BROWSER_STREAM_FPS,
    CAM_TOPICS,
    DATA_DIR,
    JOINT_NAMES,
    RECORD_FPS,
)

logger = logging.getLogger(__name__)

# These get injected by run.py
ros_bridge = None

# In-memory episode list — fast, no disk reads
_episodes_cache = []
_episodes_version = 0  # increments on any change
recorder = None
writer = None


class DatasetCreate(BaseModel):
    name: str
    robot_type: str = "anvil_openarm"


class RecordStart(BaseModel):
    task: str
    topics: list[str] = []


class QuestSync(BaseModel):
    enabled: bool = True


class HFUpload(BaseModel):
    repo_id: str
    token: str = ""
    private: bool = True


class ViewerRequest(BaseModel):
    episode: int | None = None


app = FastAPI(title="Anvil LeRobot Recorder")

# Serve static files
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
async def index():
    html_path = static_dir / "index.html"
    return HTMLResponse(html_path.read_text())


# --- Status ---

@app.get("/api/status")
async def status():
    return {
        "ros_connected": ros_bridge.connected if ros_bridge else False,
        "recorder": recorder.get_status() if recorder else None,
        "dataset": writer.dataset_name if writer else None,
    }


# --- Dataset management ---

@app.get("/api/datasets")
async def list_datasets():
    data_path = Path(DATA_DIR)
    if not data_path.exists():
        return []
    datasets = []
    for d in sorted(data_path.iterdir()):
        if d.is_dir() and (d / "meta").exists():
            info_path = d / "meta" / "info.json"
            info = {}
            if info_path.exists():
                with open(info_path) as f:
                    info = json.load(f)
            datasets.append({
                "name": d.name,
                "total_episodes": info.get("total_episodes", 0),
                "total_frames": info.get("total_frames", 0),
            })
    return datasets


@app.post("/api/dataset")
async def create_dataset(req: DatasetCreate):
    global writer, recorder, _episodes_cache, _episodes_version
    from lerobot_writer import LeRobotWriter

    writer = LeRobotWriter(req.name, req.robot_type)

    # Restore counters from existing data
    episodes = writer.get_episodes()
    _episodes_cache = list(episodes)
    _episodes_version += 1
    total_frames = sum(e.get("length", 0) for e in episodes)
    recorder.set_counters(total_frames, len(episodes))
    recorder.set_writer(writer)

    return {
        "name": req.name,
        "episodes": len(episodes),
        "frames": total_frames,
    }


@app.post("/api/dataset/load/{name}")
async def load_dataset(name: str):
    global writer, recorder, _episodes_cache, _episodes_version
    from lerobot_writer import LeRobotWriter

    ds_path = Path(DATA_DIR) / name
    if not ds_path.exists():
        return JSONResponse({"error": "Dataset not found"}, status_code=404)

    info_path = ds_path / "meta" / "info.json"
    robot_type = "anvil_openarm"
    if info_path.exists():
        with open(info_path) as f:
            info = json.load(f)
            robot_type = info.get("robot_type", robot_type)

    writer = LeRobotWriter(name, robot_type)
    episodes = writer.get_episodes()
    _episodes_cache = list(episodes)
    _episodes_version += 1
    total_frames = sum(e.get("length", 0) for e in episodes)
    recorder.set_counters(total_frames, len(episodes))
    recorder.set_writer(writer)

    # Get last used task for auto-fill
    last_task = ""
    if episodes:
        tasks = episodes[-1].get("tasks", [])
        if tasks:
            last_task = tasks[0] if isinstance(tasks[0], str) else ""

    return {
        "name": name,
        "episodes": len(episodes),
        "frames": total_frames,
        "last_task": last_task,
    }


# --- Recording ---

@app.post("/api/record/start")
async def record_start(req: RecordStart):
    if not writer:
        return JSONResponse(
            {"error": "No dataset selected. Create or load a dataset first."},
            status_code=400,
        )
    if not ros_bridge or not ros_bridge.connected:
        return JSONResponse(
            {"error": "Not connected to rosbridge"},
            status_code=503,
        )

    global _selected_topics
    task_index = writer.get_or_create_task(req.task)
    _selected_topics = req.topics  # persist for Quest-triggered recordings

    try:
        recorder.start(req.task, task_index, req.topics)
    except RuntimeError as e:
        return JSONResponse({"error": str(e)}, status_code=409)

    return {
        "status": "recording",
        "task": req.task,
        "task_index": task_index,
        "topics": req.topics,
    }


@app.post("/api/record/stop")
async def record_stop():
    global _episodes_cache, _episodes_version
    task = _quest_task or recorder._current_task or "untitled"
    result = recorder.stop()
    if result is None:
        return JSONResponse(
            {"error": "Not recording"}, status_code=400
        )
    episode_idx, num_frames = result
    # Instantly update cache
    _episodes_cache.append({
        "episode_index": episode_idx,
        "tasks": [task],
        "length": num_frames,
    })
    _episodes_version += 1
    return {
        "status": "stopped",
        "episode_index": episode_idx,
        "frames": num_frames,
    }


# --- Quest tRPC endpoints (A button = start, B button = stop) ---
# These proxy to the original webapp at :3000 AND trigger our recorder.

import urllib.request

ORIGINAL_WEBAPP_URL = "http://127.0.0.1:3000"

# Store the task text and selected topics from the UI for Quest-triggered recordings
_quest_task = ""
_selected_topics = []  # Updated when user clicks Start or changes topic checkboxes


def _proxy_to_original(procedure: str, payload: dict = None):
    """Forward a tRPC call to the original webapp (fire-and-forget)."""
    import threading

    def _do():
        url = f"{ORIGINAL_WEBAPP_URL}/trpc/{procedure}"
        data = json.dumps(payload or {}).encode("utf-8")
        req = urllib.request.Request(
            url, data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5):
                pass
        except Exception as e:
            logger.warning(f"Proxy to original webapp failed: {e}")

    threading.Thread(target=_do, daemon=True).start()


@app.post("/trpc/recording.start")
async def trpc_recording_start():
    """Called by quest_teleop_node when A button is pressed."""
    # Proxy to original webapp
    _proxy_to_original("recording.start")

    # Also start our LeRobot recording
    if writer and ros_bridge and ros_bridge.connected:
        task = _quest_task or "quest_recording"
        task_index = writer.get_or_create_task(task)
        try:
            recorder.start(task, task_index)
            logger.info(f"Quest A button: started recording (task='{task}')")
        except RuntimeError:
            pass  # Already recording

    return {"result": {"data": {"status": "recording"}}}


@app.post("/trpc/recording.stop")
async def trpc_recording_stop():
    """Called by quest_teleop_node when B button is pressed."""
    global _episodes_cache, _episodes_version
    # Proxy to original webapp
    _proxy_to_original("recording.stop")

    # Also stop our LeRobot recording
    task = _quest_task or recorder._current_task or "untitled"
    result = recorder.stop()
    if result:
        ep_idx, num_frames = result
        _episodes_cache.append({
            "episode_index": ep_idx,
            "tasks": [task],
            "length": num_frames,
        })
        _episodes_version += 1
    logger.info("Quest B button: stopped recording")
    return {"result": {"data": {"status": "stopped"}}}


@app.post("/api/quest-task")
async def set_quest_task(req: RecordStart):
    """Update the task description used for Quest-triggered recordings."""
    global _quest_task, _selected_topics
    _quest_task = req.task
    if req.topics:
        _selected_topics = req.topics
    return {"task": _quest_task, "topics": _selected_topics}


@app.post("/api/selected-topics")
async def set_selected_topics(req: dict):
    """Update the selected topics (synced from UI checkboxes for Quest use)."""
    global _selected_topics
    _selected_topics = req.get("topics", [])
    return {"topics": _selected_topics}


# --- Quest sync ---

quest_sync_enabled = True


@app.post("/api/quest-sync")
async def set_quest_sync(req: QuestSync):
    global quest_sync_enabled
    quest_sync_enabled = req.enabled
    return {"enabled": quest_sync_enabled}


@app.get("/api/quest-sync")
async def get_quest_sync():
    return {"enabled": quest_sync_enabled}


# --- Episodes ---

@app.get("/api/episodes")
async def list_episodes():
    return _episodes_cache


@app.get("/api/episodes/version")
async def episodes_version():
    return {"version": _episodes_version, "count": len(_episodes_cache)}


@app.post("/api/episodes/reload")
async def reload_episodes():
    """Force reload episodes from disk into cache."""
    global _episodes_cache, _episodes_version
    if writer:
        _episodes_cache = list(writer.get_episodes())
    else:
        _episodes_cache = []
    _episodes_version += 1
    return {"count": len(_episodes_cache)}


@app.delete("/api/episodes/{episode_index}")
async def delete_episode(episode_index: int):
    global _episodes_cache, _episodes_version
    if not writer:
        return JSONResponse({"error": "No dataset"}, status_code=400)
    writer.delete_episode(episode_index)
    _episodes_cache = [e for e in _episodes_cache if e["episode_index"] != episode_index]
    _episodes_version += 1
    # Sync recorder counters with reloaded dataset
    total_frames, episode_count = writer.get_counters()
    recorder.set_counters(total_frames, episode_count)
    return {"deleted": episode_index}


# --- Viewer ---

_viewer_proc = None

@app.post("/api/viewer")
async def launch_viewer(req: ViewerRequest):
    """Launch LeRobot dataset visualizer with Rerun web viewer."""
    global _viewer_proc

    if not writer:
        return JSONResponse({"error": "No dataset loaded"}, status_code=400)

    import subprocess
    import time

    # Close parquet writers so files have valid footers for the viewer
    try:
        writer.close_writers()
    except Exception as e:
        logger.warning(f"Failed to close writers: {e}")

    # --root expects the dataset dir itself (LeRobotDataset uses root directly)
    dataset_dir = str(writer.root.resolve())
    repo_id = writer.dataset_name
    episode = req.episode if req.episode is not None else 0

    # Validate dataset has episodes
    ep_dir = writer.root / "meta" / "episodes"
    if not ep_dir.exists() or not list(ep_dir.rglob("*.parquet")):
        return JSONResponse(
            {"error": "No episodes recorded yet. Record at least one episode first."},
            status_code=400,
        )

    venv_python = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        ".venv", "bin", "python3"
    )

    if not os.path.exists(venv_python):
        return JSONResponse(
            {"error": f"Python not found at {venv_python}"},
            status_code=500,
        )

    # Use our lightweight custom viewer (lerobot-dataset-viz OOMs on this machine)
    viewer_script = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "view_dataset.py"
    )
    cmd = [
        venv_python, viewer_script,
        "--dataset", dataset_dir,
        "--episode", str(episode),
    ]

    logger.info(f"Viewer command: {' '.join(cmd)}")
    logger.info(f"Dataset dir: {dataset_dir}, episode: {episode}")

    try:
        # Kill any existing viewer
        if _viewer_proc and _viewer_proc.poll() is None:
            _viewer_proc.terminate()
            _viewer_proc.wait(timeout=3)
            logger.info("Killed previous viewer process")
        subprocess.run(["pkill", "-f", "view_dataset"],
                       capture_output=True)

        # Don't set HF_HUB_OFFLINE — the viz tool needs local file access only
        env = {**os.environ}
        env.pop("HF_HUB_OFFLINE", None)

        # Log file for persistent debugging
        log_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "viewer.log"
        )
        log_file = open(log_path, "w")

        _viewer_proc = subprocess.Popen(
            cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env
        )

        # Wait and check if it started
        time.sleep(4)
        if _viewer_proc.poll() is not None:
            log_file.close()
            with open(log_path) as f:
                log_output = f.read()
            logger.error(f"Viewer exited with code {_viewer_proc.returncode}")
            logger.error(f"Viewer output:\n{log_output[:1000]}")
            return JSONResponse(
                {"error": f"Viewer crashed (exit {_viewer_proc.returncode}): {log_output[:300]}"},
                status_code=500,
            )

        msg = f"Viewer launched for episode {episode} (PID {_viewer_proc.pid})"
        logger.info(msg)
        logger.info(f"Viewer log: {log_path}")
        return {
            "message": msg,
            "mode": "local",
            "info": "Rerun viewer window opened on the workcell desktop",
            "log_path": log_path,
            "cmd": " ".join(cmd),
        }
    except Exception as e:
        logger.error(f"Viewer launch failed: {e}", exc_info=True)
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/viewer/status")
async def viewer_status():
    """Check viewer process status and return logs."""
    if _viewer_proc is None:
        return {"running": False, "message": "No viewer launched yet"}

    running = _viewer_proc.poll() is None
    log_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "viewer.log"
    )
    log_output = ""
    if os.path.exists(log_path):
        with open(log_path) as f:
            log_output = f.read()[-2000:]  # last 2000 chars

    return {
        "running": running,
        "pid": _viewer_proc.pid,
        "exit_code": _viewer_proc.returncode if not running else None,
        "log": log_output,
    }


# --- HuggingFace Upload ---


def _generate_readme(dataset_root, repo_id):
    """Generate README.md with HuggingFace YAML frontmatter for dataset discovery."""
    readme_path = dataset_root / "README.md"
    try:
        info_path = dataset_root / "meta" / "info.json"
        info = {}
        if info_path.exists():
            with open(info_path) as f:
                info = json.load(f)

        total_episodes = info.get("total_episodes", 0)
        total_frames = info.get("total_frames", 0)
        fps = info.get("fps", 30)
        robot_type = info.get("robot_type", "unknown")
        features = info.get("features", {})

        feature_list = "\n".join(
            f"  - `{k}`: {v.get('dtype', '?')}, shape={v.get('shape', '?')}"
            for k, v in features.items()
        )

        readme_content = f"""---
license: apache-2.0
task_categories:
- robotics
tags:
- LeRobot
configs:
- config_name: default
  data_files: data/*/*.parquet
---

# {repo_id}

LeRobot v3.0 dataset recorded with Anvil LeRobot Recorder.

## Dataset Info

- **Robot type:** {robot_type}
- **Episodes:** {total_episodes}
- **Total frames:** {total_frames}
- **FPS:** {fps}
- **Format:** LeRobot v3.0

## Features

{feature_list}
"""
        with open(readme_path, "w") as f:
            f.write(readme_content)
        logger.info(f"Generated README.md at {readme_path}")
    except Exception as e:
        logger.error(f"Failed to generate README.md: {e}")


@app.post("/api/upload/huggingface")
async def upload_huggingface(req: HFUpload):
    if not writer:
        return JSONResponse(
            {"error": "No dataset selected"},
            status_code=400,
        )

    # Close writers so parquet files are valid before upload
    try:
        writer.close_writers()
    except Exception as e:
        logger.warning(f"Failed to close writers before upload: {e}")

    # Generate README.md with HuggingFace dataset card
    _generate_readme(writer.root, req.repo_id)

    def _upload():
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=req.token if req.token else None)
            api.create_repo(
                repo_id=req.repo_id,
                repo_type="dataset",
                private=req.private,
                exist_ok=True,
            )
            api.upload_folder(
                folder_path=str(writer.root),
                repo_id=req.repo_id,
                repo_type="dataset",
            )
            logger.info(
                f"Uploaded dataset to huggingface.co/datasets/{req.repo_id}"
            )
            return True
        except Exception as e:
            logger.error(f"HuggingFace upload failed: {e}", exc_info=True)
            return False

    import threading
    t = threading.Thread(target=_upload, daemon=True)
    t.start()

    return {
        "status": "uploading",
        "repo_id": req.repo_id,
        "message": f"Uploading to huggingface.co/datasets/{req.repo_id} in background",
    }


# --- Replay ---

import threading
import time as _time

_rp = {
    "state": "idle",       # idle, playing, paused
    "data": [],            # list of 16-float arrays (observation.state)
    "frame": 0,
    "total": 0,
    "speed": 1.0,
    "episode": -1,
    "thread": None,
}
_replay_stop_event = threading.Event()
_replay_lock = threading.Lock()


def _state_to_cmd(state_16):
    """Convert state order [gripper,j1..j7] to command order [j1..j7,gripper] per arm."""
    left = state_16[0:8]
    right = state_16[8:16]
    left_cmd = list(left[1:]) + [left[0]]
    right_cmd = list(right[1:]) + [right[0]]
    return left_cmd, right_cmd


def _ramp_to_position(target_state):
    """Slowly interpolate from current position to target over ~2 seconds."""
    if not ros_bridge or not ros_bridge.connected:
        return
    js = ros_bridge.get_latest_joint_state()
    if not js or not js["position"]:
        return
    current = list(js["position"])  # state order: [grip, j1..j7] per arm
    target = list(target_state)
    ramp_steps = 60  # 2 seconds at 30Hz
    for step in range(1, ramp_steps + 1):
        if _replay_stop_event.is_set():
            return
        alpha = step / ramp_steps
        interp = [current[i] + alpha * (target[i] - current[i]) for i in range(16)]
        left_cmd, right_cmd = _state_to_cmd(interp)
        ros_bridge.publish_commands(left_cmd, right_cmd)
        _replay_stop_event.wait(1.0 / 30)


def _replay_loop():
    # Ramp to first frame before starting playback
    if _rp["data"] and _rp["frame"] == 0:
        _rp["state"] = "initializing"
        _ramp_to_position(_rp["data"][0])
        if _replay_stop_event.is_set():
            _rp["state"] = "idle"
            return
        _rp["state"] = "playing"

    while not _replay_stop_event.is_set():
        with _replay_lock:
            if _rp["state"] == "paused":
                pass
            elif _rp["state"] == "playing":
                if _rp["frame"] >= _rp["total"]:
                    _rp["state"] = "done"
                    continue
                frame = _rp["data"][_rp["frame"]]
                left_cmd, right_cmd = _state_to_cmd(frame)
                if ros_bridge:
                    ros_bridge.publish_commands(left_cmd, right_cmd)
                _rp["frame"] += 1
            else:
                break
        sleep_time = 1.0 / (RECORD_FPS * max(_rp["speed"], 0.1))
        _replay_stop_event.wait(sleep_time)


class ReplaySpeed(BaseModel):
    speed: float


class ReplaySeek(BaseModel):
    frame: int


@app.post("/api/replay/load/{episode_index}")
async def replay_load(episode_index: int):
    if not writer:
        return JSONResponse({"error": "No dataset loaded"}, status_code=400)

    _stop_replay()

    import pyarrow.parquet as pq

    try:
        writer.close_writers()
    except Exception:
        pass

    data_dir = writer.root / "data"
    frames = []
    for pq_file in sorted(data_dir.rglob("*.parquet")):
        try:
            t = pq.read_table(str(pq_file))
            for i in range(t.num_rows):
                if t.column("episode_index")[i].as_py() == episode_index:
                    state = t.column("observation.state")[i].as_py()
                    frames.append(state)
        except Exception:
            continue

    if not frames:
        return JSONResponse({"error": f"Episode {episode_index} not found in data"}, status_code=404)

    with _replay_lock:
        _rp["data"] = frames
        _rp["total"] = len(frames)
        _rp["frame"] = 0
        _rp["episode"] = episode_index
        _rp["state"] = "idle"

    return {"episode": episode_index, "frames": len(frames), "fps": RECORD_FPS}


def _stop_replay():
    _replay_stop_event.set()
    if _rp["thread"] and _rp["thread"].is_alive():
        _rp["thread"].join(timeout=2)
    _replay_stop_event.clear()
    _rp["state"] = "idle"
    _rp["thread"] = None


@app.post("/api/replay/play")
async def replay_play():
    if not _rp["data"]:
        return JSONResponse({"error": "No episode loaded"}, status_code=400)
    with _replay_lock:
        if _rp["frame"] >= _rp["total"]:
            _rp["frame"] = 0
        _rp["state"] = "playing"
    if _rp["thread"] is None or not _rp["thread"].is_alive():
        _replay_stop_event.clear()
        _rp["thread"] = threading.Thread(target=_replay_loop, daemon=True)
        _rp["thread"].start()
    return {"status": "playing"}


@app.post("/api/replay/pause")
async def replay_pause():
    with _replay_lock:
        _rp["state"] = "paused"
    return {"status": "paused"}


@app.post("/api/replay/stop")
async def replay_stop():
    _stop_replay()
    with _replay_lock:
        _rp["frame"] = 0
    return {"status": "stopped"}


@app.post("/api/replay/seek")
async def replay_seek(req: ReplaySeek):
    with _replay_lock:
        _rp["frame"] = max(0, min(req.frame, _rp["total"] - 1))
    # Ramp to the seek position in background
    if _rp["data"] and ros_bridge:
        target = _rp["data"][_rp["frame"]]
        threading.Thread(target=_ramp_to_position, args=(target,), daemon=True).start()
    return {"frame": _rp["frame"]}


@app.post("/api/replay/speed")
async def replay_speed(req: ReplaySpeed):
    _rp["speed"] = max(0.25, min(req.speed, 4.0))
    return {"speed": _rp["speed"]}


@app.get("/api/replay/status")
async def replay_status():
    return {
        "state": _rp["state"],
        "frame": _rp["frame"],
        "total_frames": _rp["total"],
        "speed": _rp["speed"],
        "episode": _rp["episode"],
    }


class JointOverride(BaseModel):
    """Only the joints the user changed. Key = 'left_3' or 'right_7', value = float."""
    overrides: dict[str, float]


@app.post("/api/replay/command")
async def replay_command(req: JointOverride):
    """Overlay changed joints onto current commands and publish."""
    if not ros_bridge or not ros_bridge.connected:
        return JSONResponse({"error": "Not connected to ROS"}, status_code=503)

    # Start from latest commands (what the controller is currently targeting)
    cmd_l, cmd_r = ros_bridge.get_latest_commands()
    left = list(cmd_l["data"]) if cmd_l else [0.0] * 8
    right = list(cmd_r["data"]) if cmd_r else [0.0] * 8

    # Overlay user changes
    for key, val in req.overrides.items():
        side, j = key.split("_")
        j = int(j)
        if side == "left":
            left[j] = val
        else:
            right[j] = val

    ros_bridge.publish_commands(left, right)
    return {"status": "sent"}


# --- WebSocket: Camera stream ---

@app.websocket("/ws/cameras")
async def ws_cameras(websocket: WebSocket):
    await websocket.accept()
    interval = 1.0 / BROWSER_STREAM_FPS

    try:
        while True:
            if ros_bridge and ros_bridge.connected:
                for cam_name in CAM_TOPICS:
                    jpeg = ros_bridge.get_latest_image(cam_name)
                    if jpeg:
                        # Send: 1 byte cam index + jpeg bytes
                        cam_idx = list(CAM_TOPICS.keys()).index(cam_name)
                        header = cam_idx.to_bytes(1, "big")
                        await websocket.send_bytes(header + jpeg)
            await asyncio.sleep(interval)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"Camera WS error: {e}")


# --- WebSocket: Joint state stream ---

@app.websocket("/ws/joints")
async def ws_joints(websocket: WebSocket):
    await websocket.accept()

    try:
        while True:
            if ros_bridge and ros_bridge.connected:
                js = ros_bridge.get_latest_joint_state()
                if js:
                    await websocket.send_json({
                        "names": js["names"],
                        "position": js["position"],
                        "velocity": js["velocity"],
                        "effort": js["effort"],
                    })
            await asyncio.sleep(0.1)  # 10Hz
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"Joints WS error: {e}")


# --- WebSocket: Observation stream (state + action for live graphs) ---

@app.websocket("/ws/observation")
async def ws_observation(websocket: WebSocket):
    await websocket.accept()

    try:
        while True:
            if ros_bridge and ros_bridge.connected:
                frame = ros_bridge.snapshot_frame()
                js = ros_bridge.get_latest_joint_state()
                names = js["names"] if js else JOINT_NAMES
                await websocket.send_json({
                    "names": names,
                    "state": frame["state"],
                    "action": frame["action"],
                })
            await asyncio.sleep(0.1)  # 10Hz
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"Observation WS error: {e}")
