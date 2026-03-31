"""Configuration constants for the Anvil LeRobot Recorder."""

ROSBRIDGE_URL = "ws://localhost:9090"
FASTAPI_PORT = 3001
RECORD_FPS = 30
BROWSER_STREAM_FPS = 5

# ROS2 Topics
JOINT_STATES_TOPIC = "/joint_states"
CMD_L_TOPIC = "/follower_l_forward_position_controller/commands"
CMD_R_TOPIC = "/follower_r_forward_position_controller/commands"

CAM_TOPICS = {
    "cam_waist": "/cam_waist/image_raw/compressed",
    "cam_chest": "/cam_chest/image_raw/compressed",
    "cam_wrist_l": "/cam_wrist_l/image_raw/compressed",
    "cam_wrist_r": "/cam_wrist_r/image_raw/compressed",
}

# Joint names in the order they appear in /joint_states
JOINT_NAMES = [
    "follower_l_finger_joint1",
    "follower_l_joint1",
    "follower_l_joint2",
    "follower_l_joint3",
    "follower_l_joint4",
    "follower_l_joint5",
    "follower_l_joint6",
    "follower_l_joint7",
    "follower_r_finger_joint1",
    "follower_r_joint1",
    "follower_r_joint2",
    "follower_r_joint3",
    "follower_r_joint4",
    "follower_r_joint5",
    "follower_r_joint6",
    "follower_r_joint7",
]

STATE_DIM = 16
ACTION_DIM = 16  # 8 left + 8 right concatenated

DATA_DIR = "./data"
MAX_EPISODE_SECONDS = 300  # 5 minute safety limit

CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
VIDEO_CODEC = "libx264"
VIDEO_PIX_FMT = "yuv420p"
