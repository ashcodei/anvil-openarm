import socket
import struct
import time

import numpy as np
import pybullet as p
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String

from control.workcell_config import ArmsControlConfig, load_arms_control_config
from quest_teleop.absolute_control_modality import AbsoluteControlModality
from quest_teleop.teleop_health import TeleopHealth
from quest_teleop.utils import RobotConfig, WebAppClient, publish_pose

# Button bitmask definitions matching ControllerTracking.h
# Left and right controllers use independent bitmask fields,
# so bit positions intentionally overlap between hands.
# Left controller buttons
BUTTON_X_BIT = 1 << 0
BUTTON_Y_BIT = 1 << 1
BUTTON_MENU_BIT = 1 << 2
BUTTON_THUMBSTICK_L_BIT = 1 << 3
# Right controller buttons
BUTTON_A_BIT = 1 << 0
BUTTON_B_BIT = 1 << 1
BUTTON_THUMBSTICK_R_BIT = 1 << 2


def create_robot_config(arms_config: ArmsControlConfig) -> RobotConfig:
    """Create a RobotConfig from an ArmsControlConfig based on arm type."""
    if arms_config.arm_type == "openarm":
        return RobotConfig(
            arms_control_config=arms_config,
            rest_position_left=[0.0, -0.174, 0.0, 1.5708, 0.0, 0.0, 0.0, 0.05],
            rest_position_right=[0.0, 0.174, 0.0, 1.5708, 0.0, 0.0, 0.0, 0.05],
            gripper_max=0.05,
            controller_to_gripper_matrix=np.array([
                [0, -1, 0, 0],
                [-1, 0, 0, 0],
                [0, 0, -1, 0],
                [0, 0, 0, 1],
            ]),
            controller_T_pivot=np.array([
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, -0.05],
                [0, 0, 0, 1],
            ]),
        )
    elif arms_config.arm_type == "openyam":
        # TODO: Adjust rest_position_left values through testing for optimal IK behavior
        return RobotConfig(
            arms_control_config=arms_config,
            rest_position_left=[0.0, 0.873, 0.873, -0.698, 0.0, 0.0, 0.044],
            rest_position_right=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.044],
            gripper_max=0.044,
            controller_to_gripper_matrix=np.array([
                [1, 0, 0, 0],
                [0, -1, 0, 0],
                [0, 0, -1, 0],
                [0, 0, 0, 1],
            ]),
            controller_T_pivot=np.array([
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]),
        )
    else:
        raise ValueError(f"Unknown arm_type: {arms_config.arm_type}")


def load_robot_config(config_path: str) -> RobotConfig:
    """Load robot config from the given YAML config path."""
    if not config_path:
        raise ValueError("arms_control_config_file parameter is empty")

    arms_config = load_arms_control_config(config_path)
    return create_robot_config(arms_config)


class QuestTeleopController(Node):
    def __init__(self):
        super().__init__("quest_teleop_controller")

        self.teleop_health = TeleopHealth(self)

        # Perform quest startup checks before starting teleoperation
        self.get_logger().info("Running startup checks...")
        self.teleop_health.run_startup_checks()

        # Load robot-specific configuration
        self.declare_parameter("arms_control_config_file", "")
        arms_control_config_file = (
            self.get_parameter("arms_control_config_file")
            .get_parameter_value()
            .string_value
        )
        self.robot_config = load_robot_config(arms_control_config_file)
        self.get_logger().info(f"Loaded robot config for arm_type: {self.robot_config.arm_type}")

        # Position scaling
        self.declare_parameter("teleop_position_scale", 1.0)
        self.position_scale = (
            self.get_parameter("teleop_position_scale")
            .get_parameter_value()
            .double_value
        )
        self.get_logger().info(f"Using teleop position scale: {self.position_scale}")
        self.declare_parameter("webapp_url", "http://127.0.0.1:3000")
        webapp_url = (
            self.get_parameter("webapp_url")
            .get_parameter_value()
            .string_value
        )
        self.get_logger().info(f"Using webapp URL: {webapp_url}")

        self.robot_id = None
        self.num_joints = None
        self.left_ee_index = -1
        self.left_joint_indices = []
        self.right_ee_index = -1
        self.right_joint_indices = []

        # Lists for Null Space IK
        self.lower_limits = []  # Lower Limits
        self.upper_limits = []  # Upper Limits
        self.joint_ranges = []  # Joint Ranges
        self.rest_poses = []  # Rest Poses
        self.home_positions = []  # Home positions for IK seeding
        self.left_velocity_limits = []
        self.right_velocity_limits = []

        self.last_published_left = None
        self.last_published_right = None
        self.last_time = time.time()

        self.left_publisher = self.create_publisher(
            Float64MultiArray, "/follower_l_forward_position_controller/commands", 10
        )
        self.right_publisher = self.create_publisher(
            Float64MultiArray, "/follower_r_forward_position_controller/commands", 10
        )

        self.left_target_pose_publisher = self.create_publisher(
            PoseStamped, "/quest_teleop/left_target_pose", 10
        )
        self.right_target_pose_publisher = self.create_publisher(
            PoseStamped, "/quest_teleop/right_target_pose", 10
        )

        self.left_controller_pose_publisher = self.create_publisher(
            PoseStamped, "/quest_teleop/left_controller_pose", 10
        )
        self.right_controller_pose_publisher = self.create_publisher(
            PoseStamped, "/quest_teleop/right_controller_pose", 10
        )

        # Socket Info
        self.ip = "127.0.0.1"
        self.port = 8081
        self.sock = None
        self.conn = None

        self.prev_right_a_button: bool | None = None
        self.prev_right_b_button: bool | None = None
        self.prev_left_x_button: bool | None = None
        self.prev_left_y_button: bool | None = None

        # Publisher for button events (consumed by external apps)
        self.button_event_publisher = self.create_publisher(
            String, "/quest_teleop/button_event", 10
        )

        # Web app client for tRPC calls
        self.webapp = WebAppClient(base_url=webapp_url, logger=self.get_logger())

        # Setup Quest Networking
        self._setup_tcp_socket()

        # Populate Robot Joint Info from URDF in PyBullet
        self.populate_joint_info()

        # tf listener for EE pose tracking
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Setup Control Modality, passing in necessary robot info
        self.control_modality = AbsoluteControlModality(
            num_joints=self.num_joints,
            left_ee_index=self.left_ee_index,
            right_ee_index=self.right_ee_index,
            left_joint_indices=self.left_joint_indices,
            right_joint_indices=self.right_joint_indices,
            lower_limits=self.lower_limits,
            upper_limits=self.upper_limits,
            joint_ranges=self.joint_ranges,
            rest_poses=self.rest_poses,
            robot_id=self.robot_id,
            left_target_pose_publisher=self.left_target_pose_publisher,
            right_target_pose_publisher=self.right_target_pose_publisher,
            tf_buffer=self.tf_buffer,
            robot_config=self.robot_config,
            logger=self.get_logger(),
        )

        self.run_teleop_loop()

    def _setup_tcp_socket(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        self.sock.bind((self.ip, self.port))
        self.sock.listen(1)
        self.get_logger().info(f"Listening for controller data on TCP {self.ip}:{self.port}")
        self.get_logger().info("Waiting for a connection...")

        # This will block until a client connects.
        self.conn, addr = self.sock.accept()
        self.get_logger().info(f"Connection from {addr}")


    def populate_joint_info(self):
        p.connect(p.DIRECT)

        # Load Robot URDF
        urdf_path = "/workspace/ros2/src/quest_teleop/config/robot_description.urdf"

        # load robot into pybullet and populate joint/EE info
        self.robot_id = p.loadURDF(urdf_path, useFixedBase=True)
        self.num_joints = p.getNumJoints(self.robot_id)

        rest_position_left = self.robot_config.rest_position_left
        rest_position_right = self.robot_config.rest_position_right

        arms_config = self.robot_config.arms_control_config
        left_expected_joint_names = arms_config.expected_joint_names("follower_l")
        right_expected_joint_names = arms_config.expected_joint_names("follower_r")
        tcp_link_left = self.robot_config.tcp_link("follower_l")
        tcp_link_right = self.robot_config.tcp_link("follower_r")

        for i in range(self.num_joints):
            info = p.getJointInfo(self.robot_id, i)
            joint_name = info[1].decode("utf-8")

            # Handle Null Space Lists
            if info[2] != p.JOINT_FIXED:
                lower_limit = info[8]
                upper_limit = info[9]
                velocity_limit = info[11]
                self.lower_limits.append(lower_limit)
                self.upper_limits.append(upper_limit)
                self.joint_ranges.append(upper_limit - lower_limit)

                if joint_name in left_expected_joint_names:
                    rest_pose = rest_position_left[left_expected_joint_names.index(joint_name)]
                elif joint_name in right_expected_joint_names:
                    rest_pose = rest_position_right[right_expected_joint_names.index(joint_name)]
                else:
                    # The URDF contains extra dynamic joints that are not used in the control.
                    rest_pose = 0

                self.rest_poses.append(rest_pose)

                # Print joint info
                self.get_logger().info(
                    f"Joint {i}: {joint_name}, Lower Limit: {lower_limit}, Upper Limit: {upper_limit}, Velocity Limit: {velocity_limit}"
                )

            # Find end effectors
            if tcp_link_left in joint_name:
                self.left_ee_index = i
            elif tcp_link_right in joint_name:
                self.right_ee_index = i
            # Find left arm joints
            if "follower_l_joint" in joint_name and info[2] != p.JOINT_FIXED:
                self.left_joint_indices.append(i)
                self.left_velocity_limits.append(velocity_limit)
            # Find right arm joints
            if "follower_r_joint" in joint_name and info[2] != p.JOINT_FIXED:
                self.right_joint_indices.append(i)
                self.right_velocity_limits.append(velocity_limit)

        self.get_logger().info(f"Left Joint Indices: {self.left_joint_indices}")
        self.get_logger().info(f"Right Joint Indices: {self.right_joint_indices}")

        # Validate EE indices - left arm is required, right arm is optional
        if self.left_ee_index == -1:
            raise ValueError("Left end-effector index not found in URDF.")
        if self.right_ee_index == -1:
            self.get_logger().warn("Right end-effector not found in URDF. Running in single-arm mode.")

    def run_teleop_loop(self):
        while True:
            # Update TF and handle callbacks
            rclpy.spin_once(self, timeout_sec=0)

            data: dict | None = self.get_raw_controller_data()
            if not data:
                continue

            if data.get("right_a_pressed"):
                # Attempts recording start using the default session
                self.get_logger().info("Sending request to start recording")
                self.webapp.post("recording.start")

            if data.get("right_b_pressed"):
                self.get_logger().info("Sending request to stop recording")
                self.webapp.post("recording.stop")

            # Publish raw controller poses as they come in for metrics collection.
            left_pos = data.get("left_controller_pos")
            left_orn = data.get("left_controller_orn")
            if left_pos is not None and left_orn is not None:
                publish_pose(
                    self.left_controller_pose_publisher,
                    left_pos,
                    left_orn,
                    "quest_world",
                    stamp=self.get_clock().now().to_msg(),
                )
            right_pos = data.get("right_controller_pos")
            right_orn = data.get("right_controller_orn")
            if right_pos is not None and right_orn is not None:
                publish_pose(
                    self.right_controller_pose_publisher,
                    right_pos,
                    right_orn,
                    "quest_world",
                    stamp=self.get_clock().now().to_msg(),
                )

            active_poses_left, active_poses_right = (
                self.control_modality.get_target_joint_positions(data)
            )

            # --- Apply Velocity Limiting ---
            now = time.time()
            dt = now - self.last_time
            self.last_time = now

            if active_poses_left is not None:
                if self.last_published_left is None:
                    self.last_published_left = active_poses_left

                # Limit each joint (excluding gripper for now, or use a high limit)
                limited_poses_left = []
                for i in range(len(self.left_joint_indices)):
                    target = active_poses_left[i]
                    prev = self.last_published_left[i]
                    limit = self.left_velocity_limits[i]

                    max_delta = limit * dt
                    clamped = np.clip(target, prev - max_delta, prev + max_delta)
                    limited_poses_left.append(float(clamped))

                # Add gripper (no limit applied here for now, or could add one)
                limited_poses_left.append(active_poses_left[-1])

                self.last_published_left = limited_poses_left

                msg = Float64MultiArray()
                msg.data = limited_poses_left
                self.left_publisher.publish(msg)

            if active_poses_right is not None:
                if self.last_published_right is None:
                    self.last_published_right = active_poses_right

                limited_poses_right = []
                for i in range(len(self.right_joint_indices)):
                    target = active_poses_right[i]
                    prev = self.last_published_right[i]
                    limit = self.right_velocity_limits[i]

                    max_delta = limit * dt
                    clamped = np.clip(target, prev - max_delta, prev + max_delta)
                    limited_poses_right.append(float(clamped))

                limited_poses_right.append(active_poses_right[-1])

                self.last_published_right = limited_poses_right

                msg = Float64MultiArray()
                msg.data = limited_poses_right
                self.right_publisher.publish(msg)

            self.teleop_health.update_controller_tracking(
                left_tracked=data.get("left_controller_tracked", False),
                right_tracked=data.get("right_controller_tracked", False),
            )
            self.teleop_health.iterate_recurring_checks()

    def get_raw_controller_data(self) -> dict | None:
        data = None
        try:
            # For TCP, we need to ensure we receive the full packet.
            # The total packet size is 112 bytes.
            data = self.conn.recv(112)
            if not data:
                self.get_logger().warn("TCP client disconnected.")
                # Handle reconnection or shutdown
                self.conn.close()
                self.conn = None
                # Attempt to accept a new connection. Block until a new client connects.
                self.get_logger().info("Waiting for a new connection...")
                self.conn, addr = self.sock.accept()
                self.get_logger().info(f"New connection from {addr}")
                return None
        except (BlockingIOError, socket.timeout):
            return None
        except Exception as e:
            self.get_logger().error(f"Error receiving data: {e}")
            return None

        if not data:
            return None

        # 8 bytes: timestamp (unsigned long long, Q)
        # 52 bytes: right controller data
        # 52 bytes: left controller data
        # Total: 112 bytes

        if len(data) < 112:
            self.get_logger().warn(f"Received incomplete packet: {len(data)} bytes")
            return None

        fmt = "<3f4fff2fIB" # 49 bytes (3 x padding at end), need to match sender

        try:
            # Unpack right controller data (offset 8)
            r_data = data[8:60]
            r = struct.unpack_from(fmt, r_data, 0)

            # Unpack left controller data (offset 60)
            l_data = data[60:112]
            l = struct.unpack_from(fmt, l_data, 0)
        except struct.error as e:
            self.get_logger().error(f"Failed to unpack controller data: {e}")
            return None

        right_buttons = int(r[11])
        right_a = bool(right_buttons & BUTTON_A_BIT)
        right_b = bool(right_buttons & BUTTON_B_BIT)
        # Edge detection for right A button.
        # Assume the button is not pressed at start and ignore if it is.
        right_a_pressed = self.prev_right_a_button is not None and right_a and not self.prev_right_a_button
        self.prev_right_a_button = right_a

        # Edge detection for right B button (e.g. stop recording).
        right_b_pressed = self.prev_right_b_button is not None and right_b and not self.prev_right_b_button
        self.prev_right_b_button = right_b

        # Edge detection for left X and Y buttons
        left_buttons = int(l[11])
        left_x = bool(left_buttons & BUTTON_X_BIT)
        left_y = bool(left_buttons & BUTTON_Y_BIT)
        left_x_pressed = self.prev_left_x_button is not None and left_x and not self.prev_left_x_button
        self.prev_left_x_button = left_x
        left_y_pressed = self.prev_left_y_button is not None and left_y and not self.prev_left_y_button
        self.prev_left_y_button = left_y

        # Publish button events for external apps
        for btn_name, pressed in [("A", right_a_pressed), ("B", right_b_pressed),
                                   ("X", left_x_pressed), ("Y", left_y_pressed)]:
            if pressed:
                msg = String()
                msg.data = btn_name
                self.button_event_publisher.publish(msg)
        left_controller_data = dict(
            pos=(float(l[0]), float(l[1]), float(l[2])),
            orn=(float(l[3]), float(l[4]), float(l[5]), float(l[6])),
            trigger1=float(l[7]),
            trigger2=float(l[8]),
            tracked=bool(l[12])
        )
        right_controller_data = dict(
            pos=(float(r[0]), float(r[1]), float(r[2])),
            orn=(float(r[3]), float(r[4]), float(r[5]), float(r[6])),
            trigger1=float(r[7]),
            trigger2=float(r[8]),
            tracked=bool(r[12])
        )

        arms_cfg = self.robot_config.arms_control_config.arms
        left_arm_controller = (arms_cfg["follower_l"].vr_controller if "follower_l" in arms_cfg else "left") or "left"
        right_arm_controller = (arms_cfg["follower_r"].vr_controller if "follower_r" in arms_cfg else "right") or "right"

        left_arm_controller_data = left_controller_data if left_arm_controller=="left" else right_controller_data
        right_arm_controller_data = right_controller_data if right_arm_controller=="right" else left_controller_data

        raw_left_arm_controller_pos = left_arm_controller_data["pos"]
        raw_right_arm_controller_pos = right_arm_controller_data["pos"]

        raw_left_arm_controller_pos = tuple(self.position_scale * x for x in raw_left_arm_controller_pos)
        raw_right_arm_controller_pos = tuple(self.position_scale * x for x in raw_right_arm_controller_pos)

        raw_data = dict(
            left_controller_pos=raw_left_arm_controller_pos,
            left_controller_orn=left_arm_controller_data["orn"],
            left_trigger1=left_arm_controller_data["trigger1"],
            left_trigger2=left_arm_controller_data["trigger2"],
            left_controller_tracked=left_arm_controller_data["tracked"],
            right_controller_pos=raw_right_arm_controller_pos,
            right_controller_orn=right_arm_controller_data["orn"],
            right_trigger1=right_arm_controller_data["trigger1"],
            right_trigger2=right_arm_controller_data["trigger2"],
            # We don't remap controller button presses, so we use the original data.
            right_a_pressed=right_a_pressed,
            right_b_pressed=right_b_pressed,
            left_x_pressed=left_x_pressed,
            left_y_pressed=left_y_pressed,
            right_controller_tracked=right_arm_controller_data["tracked"],
        )
        return raw_data


def main(args=None):
    rclpy.init(args=args)

    quest_teleop_controller = QuestTeleopController()

    rclpy.spin(quest_teleop_controller)

    # Destroy the node explicitly
    # (optional - otherwise it will be done automatically
    # when the garbage collector destroys the node object)
    quest_teleop_controller.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
