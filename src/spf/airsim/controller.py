import threading
import time
from math import sqrt

import airsim
from pynput.keyboard import Listener


class AirSimController:
    """
    Thin execution layer for AirSim.

    The controller no longer performs VLM reasoning or action projection.
    It only exposes direct motion primitives, odometry access, and a manual stop.
    """

    def __init__(self, image_width=1920, image_height=1080, config=None):
        self.config = config or {}
        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()
        self.client.enableApiControl(True)
        self.client.armDisarm(True)

        if self.config:
            wind_x = self.config.get("wind_x", 0.0)
            wind_y = self.config.get("wind_y", 0.0)
            wind_z = self.config.get("wind_z", 0.0)
            wind = airsim.Vector3r(wind_x, wind_y, wind_z)
            self.client.simSetWind(wind)
            print(f"Wind set to: X={wind_x}, Y={wind_y}, Z={wind_z} m/s (NED frame)")

        self.image_width = image_width
        self.image_height = image_height
        self.control_dt = max(float(self.config.get("decision_period", 1.0 / 30.0)), 0.02)
        self.manual_stop_requested = False
        self.goal_hovered = False

        self._command_lock = threading.Lock()
        self._last_velocity_command = (0.0, 0.0, 0.0, 0.0)
        self._last_velocity_timestamp = 0.0

        self.key_listener = Listener(on_press=self._on_key_press)
        self.key_listener.daemon = True
        self.key_listener.start()

        print(
            "[AirSimController] Initialized execution layer "
            f"(dt={self.control_dt:.3f}s, image={self.image_width}x{self.image_height})"
        )

    def takeoff(self):
        print("Taking off...")
        self.client.takeoffAsync().join()
        print("Takeoff complete")

    def stop(self, land=True, skip_hover=False, keep_hover=False):
        if hasattr(self, "key_listener") and self.key_listener.is_alive():
            self.key_listener.stop()

        if not skip_hover:
            self.hover()

        if keep_hover:
            return

        if land:
            self._safe_land()
        else:
            self._safe_disarm_and_release()

    def hover(self):
        self.send_body_velocity(0.0, 0.0, 0.0, yaw_rate=0.0, duration=0.1)
        self.goal_hovered = True
        self._safe_hover()

    def send_body_velocity(self, vx, vy, vz, yaw_rate=0.0, duration=None):
        if duration is None:
            duration = self.control_dt

        duration = max(float(duration), 0.02)
        yaw_mode = airsim.YawMode(is_rate=True, yaw_or_rate=float(yaw_rate))

        with self._command_lock:
            self._last_velocity_command = (float(vx), float(vy), float(vz), float(yaw_rate))
            self._last_velocity_timestamp = time.time()

        self.client.moveByVelocityBodyFrameAsync(
            float(vx),
            float(vy),
            float(vz),
            duration,
            airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode,
        )

    def stop_motion_immediately(self):
        try:
            self.client.cancelLastTask()
        except Exception as e:
            print(f"[AirSimController] cancelLastTask failed: {e}")

        try:
            self.send_body_velocity(0.0, 0.0, 0.0, yaw_rate=0.0, duration=0.1)
        except Exception as e:
            print(f"[AirSimController] Zero velocity command failed: {e}")

        self.goal_hovered = True
        self._safe_hover()

    def request_manual_stop(self):
        if self.manual_stop_requested:
            return

        self.manual_stop_requested = True
        print("\n[MANUAL STOP] Stop requested by user (key: ·)")
        self.stop_motion_immediately()

    def is_manual_stop_requested(self):
        return self.manual_stop_requested

    def get_odometry(self):
        state = self.client.getMultirotorState().kinematics_estimated
        position = state.position
        linear_velocity = state.linear_velocity
        angular_velocity = state.angular_velocity
        orientation = state.orientation
        return {
            "position": (
                float(position.x_val),
                float(position.y_val),
                float(position.z_val),
            ),
            "linear_velocity": (
                float(linear_velocity.x_val),
                float(linear_velocity.y_val),
                float(linear_velocity.z_val),
            ),
            "angular_velocity": (
                float(angular_velocity.x_val),
                float(angular_velocity.y_val),
                float(angular_velocity.z_val),
            ),
            "orientation": (
                float(orientation.w_val),
                float(orientation.x_val),
                float(orientation.y_val),
                float(orientation.z_val),
            ),
            "timestamp": time.time(),
        }

    def get_position_tuple(self):
        odom = self.get_odometry()
        return odom["position"]

    def get_displacement(self, start_position):
        if start_position is None:
            return None

        current_position = self.get_position_tuple()
        dx = current_position[0] - start_position[0]
        dy = current_position[1] - start_position[1]
        dz = current_position[2] - start_position[2]
        distance = sqrt(dx * dx + dy * dy + dz * dz)
        return distance

    def _on_key_press(self, key):
        try:
            if hasattr(key, "char") and key.char:
                if key.char in {"·"}:
                    self.request_manual_stop()
        except Exception as e:
            print(f"[AirSimController] Keyboard listener error: {e}")

    def _safe_hover(self):
        try:
            self.client.hoverAsync().join()
        except Exception as e:
            print(f"[AirSimController] Hover cleanup skipped due to error: {e}")

    def _safe_land(self):
        try:
            self.client.landAsync().join()
        except Exception as e:
            print(f"[AirSimController] Land cleanup skipped due to error: {e}")
        self._safe_disarm_and_release()

    def _safe_disarm_and_release(self):
        try:
            self.client.armDisarm(False)
        except Exception as e:
            print(f"[AirSimController] armDisarm(False) failed during cleanup: {e}")
        try:
            self.client.enableApiControl(False)
        except Exception as e:
            print(f"[AirSimController] enableApiControl(False) failed during cleanup: {e}")
