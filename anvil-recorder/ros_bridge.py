"""ROS bridge connection manager using roslibpy."""

import base64
import threading
import time
import logging
from collections import deque

import roslibpy

from config import (
    ROSBRIDGE_URL,
    JOINT_STATES_TOPIC,
    CMD_L_TOPIC,
    CMD_R_TOPIC,
    CAM_TOPICS,
)

RECORDING_STATUS_TOPIC = "/recording_status"
BUTTON_EVENT_TOPIC = "/quest_teleop/button_event"

logger = logging.getLogger(__name__)


class RosBridge:
    """Manages connection to rosbridge and topic subscriptions."""

    def __init__(self, url: str = ROSBRIDGE_URL):
        self.url = url
        self.ros = None
        self._connected = False
        self._lock = threading.Lock()

        # Latest values for UI display
        self._latest_joint_state = None
        self._latest_images = {}  # cam_name -> jpeg bytes
        self._latest_cmd_l = None
        self._latest_cmd_r = None

        # Recording buffers (only filled when recording)
        self._recording = False
        self._joint_buffer = deque(maxlen=1000)  # ~2s at 500Hz
        self._cmd_l_buffer = deque(maxlen=100)
        self._cmd_r_buffer = deque(maxlen=100)
        self._image_buffers = {
            name: deque(maxlen=5) for name in CAM_TOPICS
        }

        self._subscribers = []

        # Publishers for replay/slider commands
        self._pub_cmd_l = None
        self._pub_cmd_r = None

        # Recording status sync from original webapp
        self._external_recording = False
        self._on_external_recording_change = None

        # Button event callback
        self._on_button_event = None

    @property
    def connected(self) -> bool:
        return self._connected and self.ros is not None and self.ros.is_connected

    def connect(self):
        """Connect to rosbridge in background."""
        def _connect_loop():
            while True:
                try:
                    logger.info(f"Connecting to rosbridge at {self.url}...")
                    self.ros = roslibpy.Ros(host=self.url.split("//")[1].split(":")[0],
                                            port=int(self.url.split(":")[-1]))
                    self.ros.run()
                    self._connected = True
                    logger.info("Connected to rosbridge")
                    self._subscribe_all()
                    # Block until disconnected
                    while self.ros.is_connected:
                        time.sleep(1)
                    logger.warning("Disconnected from rosbridge")
                    self._connected = False
                except Exception as e:
                    logger.error(f"rosbridge connection error: {e}")
                    self._connected = False
                time.sleep(2)

        t = threading.Thread(target=_connect_loop, daemon=True)
        t.start()

    def _subscribe_all(self):
        """Subscribe to all required topics."""
        self._subscribers.clear()

        # Joint states — throttled from 500Hz to ~30Hz
        sub = roslibpy.Topic(self.ros, JOINT_STATES_TOPIC,
                             "sensor_msgs/JointState",
                             throttle_rate=33)
        sub.subscribe(self._on_joint_state)
        self._subscribers.append(sub)

        # Command topics
        sub_l = roslibpy.Topic(self.ros, CMD_L_TOPIC,
                               "std_msgs/Float64MultiArray")
        sub_l.subscribe(self._on_cmd_l)
        self._subscribers.append(sub_l)

        sub_r = roslibpy.Topic(self.ros, CMD_R_TOPIC,
                               "std_msgs/Float64MultiArray")
        sub_r.subscribe(self._on_cmd_r)
        self._subscribers.append(sub_r)

        # Camera topics — throttled to reduce rosbridge CPU load
        # 33ms = ~30fps for recording, rosbridge handles the throttling
        for cam_name, topic in CAM_TOPICS.items():
            sub = roslibpy.Topic(self.ros, topic,
                                 "sensor_msgs/CompressedImage",
                                 throttle_rate=33)
            sub.subscribe(lambda msg, cn=cam_name: self._on_image(cn, msg))
            self._subscribers.append(sub)

        # Recording status from original webapp
        sub_rec = roslibpy.Topic(self.ros, RECORDING_STATUS_TOPIC,
                                  "anvil_msgs/RecordingStatus")
        sub_rec.subscribe(self._on_recording_status)
        self._subscribers.append(sub_rec)

        # Quest button events
        sub_btn = roslibpy.Topic(self.ros, BUTTON_EVENT_TOPIC,
                                  "std_msgs/String")
        sub_btn.subscribe(self._on_button_event_msg)
        self._subscribers.append(sub_btn)

        logger.info("Subscribed to all topics")

        # Start polling recording status as backup
        self._start_recording_status_poll()

    def _on_joint_state(self, msg):
        ts = time.monotonic()
        positions = msg.get("position", [])
        with self._lock:
            self._latest_joint_state = {
                "names": msg.get("name", []),
                "position": positions,
                "velocity": msg.get("velocity", []),
                "effort": msg.get("effort", []),
                "timestamp": ts,
            }
            if self._recording:
                self._joint_buffer.append((ts, list(positions)))

    def _on_cmd_l(self, msg):
        ts = time.monotonic()
        data = msg.get("data", [])
        with self._lock:
            self._latest_cmd_l = {"data": data, "timestamp": ts}
            if self._recording:
                self._cmd_l_buffer.append((ts, list(data)))

    def _on_cmd_r(self, msg):
        ts = time.monotonic()
        data = msg.get("data", [])
        with self._lock:
            self._latest_cmd_r = {"data": data, "timestamp": ts}
            if self._recording:
                self._cmd_r_buffer.append((ts, list(data)))

    def _on_image(self, cam_name: str, msg):
        ts = time.monotonic()
        # rosbridge sends CompressedImage.data as base64 string
        raw = msg.get("data", "")
        if isinstance(raw, str):
            jpeg_bytes = base64.b64decode(raw)
        else:
            jpeg_bytes = raw

        with self._lock:
            self._latest_images[cam_name] = {
                "data": jpeg_bytes,
                "timestamp": ts,
                "format": msg.get("format", "jpeg"),
            }
            if self._recording:
                self._image_buffers[cam_name].append(
                    (ts, jpeg_bytes)
                )

    def _on_recording_status(self, msg):
        new_state = msg.get("is_recording", False)
        with self._lock:
            old_state = self._external_recording
            self._external_recording = new_state
        if new_state != old_state:
            logger.info(f"Recording status changed: {old_state} -> {new_state}")
            if self._on_external_recording_change:
                self._on_external_recording_change(new_state)

    def _start_recording_status_poll(self):
        """Poll /get_recording_status service every 0.5s as backup."""
        def _poll():
            service = roslibpy.Service(
                self.ros, "/get_recording_status",
                "anvil_msgs/srv/GetRecordingStatus"
            )
            while self.ros and self.ros.is_connected:
                try:
                    result = service.call(roslibpy.ServiceRequest(), timeout=2)
                    is_recording = result.get("is_recording", False)
                    with self._lock:
                        old_state = self._external_recording
                        self._external_recording = is_recording
                    if is_recording != old_state:
                        logger.info(
                            f"Recording status poll: {old_state} -> {is_recording}"
                        )
                        if self._on_external_recording_change:
                            self._on_external_recording_change(is_recording)
                except Exception:
                    pass
                time.sleep(0.5)

        t = threading.Thread(target=_poll, daemon=True)
        t.start()

    def _on_button_event_msg(self, msg):
        button = msg.get("data", "")
        if button and self._on_button_event:
            logger.info(f"Quest button pressed: {button}")
            self._on_button_event(button)

    def set_button_event_callback(self, callback):
        """Set callback for Quest button events.

        callback(button: str) — "A", "B", "X", or "Y"
        """
        self._on_button_event = callback

    def set_external_recording_callback(self, callback):
        """Set callback for when external recording state changes.

        callback(is_recording: bool)
        """
        self._on_external_recording_change = callback

    @property
    def external_recording(self):
        with self._lock:
            return self._external_recording

    # --- Public getters ---

    def get_latest_joint_state(self):
        with self._lock:
            return self._latest_joint_state

    def get_latest_image(self, cam_name: str):
        with self._lock:
            img = self._latest_images.get(cam_name)
            if img:
                return img["data"]
            return None

    def get_latest_commands(self):
        with self._lock:
            return self._latest_cmd_l, self._latest_cmd_r

    # --- Recording control ---

    def start_recording(self):
        with self._lock:
            self._recording = True
            self._joint_buffer.clear()
            self._cmd_l_buffer.clear()
            self._cmd_r_buffer.clear()
            for buf in self._image_buffers.values():
                buf.clear()

    def stop_recording(self):
        with self._lock:
            self._recording = False

    def snapshot_frame(self):
        """Get the latest values for a recording frame.

        Returns a dict with state, action, and images.
        """
        with self._lock:
            state = None
            if self._latest_joint_state:
                state = list(self._latest_joint_state["position"])

            cmd_l = self._latest_cmd_l["data"] if self._latest_cmd_l else None
            cmd_r = self._latest_cmd_r["data"] if self._latest_cmd_r else None

            if cmd_l and cmd_r:
                # Command topics publish [j1..j7, gripper] but state order
                # is [gripper, j1..j7]. Rotate gripper to front to match.
                cl = list(cmd_l)
                cr = list(cmd_r)
                action = [cl[-1]] + cl[:-1] + [cr[-1]] + cr[:-1]
            elif state:
                # Fallback: use current state as action (robot stationary)
                action = list(state)
            else:
                action = [0.0] * 16

            images = {}
            for cam_name in CAM_TOPICS:
                img = self._latest_images.get(cam_name)
                if img:
                    images[cam_name] = img["data"]

            return {
                "state": state or [0.0] * 16,
                "action": action,
                "images": images,
            }

    def publish_commands(self, left_cmd: list, right_cmd: list):
        """Publish joint commands to both arm controllers.

        Args must be in command order: [j1,j2,j3,j4,j5,j6,j7,gripper].
        """
        if not self.connected:
            return False
        if self._pub_cmd_l is None:
            self._pub_cmd_l = roslibpy.Topic(
                self.ros, CMD_L_TOPIC, "std_msgs/Float64MultiArray")
            self._pub_cmd_r = roslibpy.Topic(
                self.ros, CMD_R_TOPIC, "std_msgs/Float64MultiArray")
        self._pub_cmd_l.publish(roslibpy.Message({"data": left_cmd}))
        self._pub_cmd_r.publish(roslibpy.Message({"data": right_cmd}))
        return True

    def disconnect(self):
        if self.ros:
            try:
                if self._pub_cmd_l:
                    self._pub_cmd_l.unadvertise()
                if self._pub_cmd_r:
                    self._pub_cmd_r.unadvertise()
                for sub in self._subscribers:
                    sub.unsubscribe()
                self.ros.terminate()
            except Exception:
                pass
