"""Demo entry point — same as run.py but serves static images instead of live cameras."""

import argparse
import logging
import signal
import sys
from pathlib import Path

import uvicorn

from config import DATA_DIR, FASTAPI_PORT, ROSBRIDGE_URL


def main():
    parser = argparse.ArgumentParser(
        description="Anvil LeRobot Recorder (Demo Mode)"
    )
    parser.add_argument(
        "--port", type=int, default=FASTAPI_PORT,
        help=f"Web server port (default: {FASTAPI_PORT})",
    )
    parser.add_argument(
        "--rosbridge", type=str, default=ROSBRIDGE_URL,
        help=f"rosbridge WebSocket URL (default: {ROSBRIDGE_URL})",
    )
    parser.add_argument(
        "--data-dir", type=str, default=DATA_DIR,
        help=f"Data output directory (default: {DATA_DIR})",
    )
    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Update config
    import config
    config.DATA_DIR = args.data_dir
    config.ROSBRIDGE_URL = args.rosbridge

    # Initialize components
    from ros_bridge import RosBridge
    from recorder import Recorder
    import app as app_module

    ros = RosBridge(url=args.rosbridge)
    rec = Recorder(ros)
    app_module.ros_bridge = ros
    app_module.recorder = rec

    # --- Patch: load static images and inject into ros_bridge ---
    assets = Path(__file__).parent / "assets"
    cam_image_map = {
        "cam_waist": assets / "waist.png",
        "cam_chest": assets / "chest.png",
        "cam_wrist_l": assets / "left.png",
        "cam_wrist_r": assets / "right.png",
    }
    for cam_name, img_path in cam_image_map.items():
        if img_path.exists():
            from PIL import Image
            import io
            img = Image.open(img_path).convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            jpeg_bytes = buf.getvalue()
            import time
            ros._latest_images[cam_name] = {
                "data": jpeg_bytes,
                "timestamp": time.monotonic(),
                "format": "jpeg",
            }
            logging.info(f"Demo: loaded {img_path.name} for {cam_name}")
        else:
            logging.warning(f"Demo: asset not found: {img_path}")

    # Fake the connection so the UI shows "connected"
    ros._connected = True
    logging.info("Demo mode: using static images, ROS connection faked")

    # Sync with external recording (Quest A-button via original webapp)
    def on_external_recording_change(is_recording):
        from recorder import RecorderState
        logging.info(f"External recording changed: is_recording={is_recording}, sync_enabled={app_module.quest_sync_enabled}, state={rec.state.value}, writer={'yes' if app_module.writer else 'no'}")
        if not app_module.quest_sync_enabled:
            return
        if is_recording and rec.state == RecorderState.IDLE:
            if app_module.writer:
                task = app_module._quest_task or rec._current_task or "untitled"
                task_index = app_module.writer.get_or_create_task(task)
                topics = app_module._selected_topics
                try:
                    rec.start(task, task_index, topics)
                    logging.info(f"Auto-started recording (synced with Quest/webapp, task='{task}', topics={topics})")
                except RuntimeError as e:
                    logging.error(f"Auto-start failed: {e}")
            else:
                logging.warning("Cannot auto-start: no dataset loaded")
        elif not is_recording and rec.state == RecorderState.RECORDING:
            rec.stop()
            logging.info("Auto-stopped recording (synced with Quest/webapp)")

    ros.set_external_recording_callback(on_external_recording_change)

    # Quest button handler: Y=start, X=delete, B=stop (our app only)
    def on_button_event(button):
        from recorder import RecorderState

        if button == "Y":
            if rec.state != RecorderState.IDLE:
                logging.warning("Quest Y: already recording")
                return
            if not app_module.writer:
                logging.warning("Quest Y: no dataset loaded")
                return
            task = app_module._quest_task or rec._current_task or "untitled"
            task_index = app_module.writer.get_or_create_task(task)
            topics = app_module._selected_topics
            try:
                rec.start(task, task_index, topics)
                logging.info(f"Quest Y: started recording (task='{task}', topics={topics})")
            except RuntimeError as e:
                logging.error(f"Quest Y: start failed: {e}")

        elif button == "B":
            if rec.state == RecorderState.RECORDING:
                rec.stop()
                logging.info("Quest B: stopped recording")

        elif button == "X":
            if not app_module.writer:
                logging.warning("Quest X: no dataset loaded")
                return
            if rec.state == RecorderState.RECORDING:
                rec.discard()
                logging.info("Quest X: discarded current recording")
                return
            episodes = app_module.writer.get_episodes()
            if episodes:
                last = episodes[-1]
                app_module.writer.delete_episode(last["episode_index"])
                rec.episode_count = max(0, rec.episode_count - 1)
                rec.global_frame_index = max(
                    0, rec.global_frame_index - last["length"]
                )
                logging.info(
                    f"Quest X: deleted episode {last['episode_index']}"
                )
            else:
                logging.warning("Quest X: no episodes to delete")

    ros.set_button_event_callback(on_button_event)

    # Skip ros.connect() — demo mode doesn't need ROS

    # Graceful shutdown
    def shutdown(sig, frame):
        logging.info("Shutting down...")
        rec.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # Start server
    logging.info(
        f"Starting Anvil LeRobot Recorder (DEMO) on http://0.0.0.0:{args.port}"
    )
    logging.info(f"Data dir: {args.data_dir}")

    uvicorn.run(
        app_module.app,
        host="0.0.0.0",
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
