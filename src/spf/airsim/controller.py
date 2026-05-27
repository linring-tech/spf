import queue
import threading
import time
from collections import deque
from math import sqrt

import airsim
from pynput.keyboard import Listener

from ..base.drone_space import ActionPoint
from .action_projector import AirSimActionProjector
from .drone_space import AirSimDroneActionSpace


class AirSimController:
    def __init__(
        self, adaptive_mode=True, image_width=1920, image_height=1080, config=None
    ):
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

        self.action_queue = queue.Queue()
        self.running = True
        self.action_history = deque(maxlen=5)
        self.adaptive_mode = adaptive_mode

        self.image_width = image_width
        self.image_height = image_height
        self.goal_stop_enabled = bool(self.config.get("goal_stop_enabled", True))
        self.goal_depth_threshold = float(
            self.config.get("goal_depth_threshold", 1.5)
        )
        self.goal_center_tolerance_px = int(
            self.config.get("goal_center_tolerance_px", 80)
        )
        self.goal_hold_frames = max(1, int(self.config.get("goal_hold_frames", 3)))
        self.goal_reached_streak = 0
        self.goal_reached = False
        self.goal_hovered = False
        self.manual_stop_requested = False

        self.control_thread = threading.Thread(target=self._control_loop)
        self.control_thread.daemon = True
        self.control_thread.start()

        self.key_listener = Listener(on_press=self._on_key_press)
        self.key_listener.daemon = True
        self.key_listener.start()

        self.action_space = AirSimDroneActionSpace()
        self.action_projector = AirSimActionProjector(
            image_width=self.image_width,
            image_height=self.image_height,
            adaptive_mode=self.adaptive_mode,
            config_path="config_airsim.yaml",
            config=self.config,
        )

        print(
            f"AirSimController initialized in {'adaptive' if self.adaptive_mode else 'obstacle'} mode."
        )

    def _control_loop(self):
        """Separate thread for drone control."""
        while self.running:
            has_task = False
            try:
                action = self.action_queue.get(timeout=0.1)
                has_task = True
                if action:
                    self._execute_action(action)
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Control error: {e}")
            finally:
                if has_task:
                    self.action_queue.task_done()

    def _execute_action(self, command_tuple):
        """Execute a single AirSim command."""
        command_type, params = command_tuple

        try:
            if command_type == "rotate_yaw":
                angle = params["angle"]
                yaw_rate = params.get("yaw_rate", 30.0)
                duration = abs(angle) / yaw_rate
                rate = yaw_rate if angle > 0 else -yaw_rate
                print(f"Executing rotate_yaw: {angle:.1f} deg at {yaw_rate:.1f} deg/s")
                self.client.rotateByYawRateAsync(rate, duration).join()
                self.client.hoverAsync().join()

            elif command_type == "move_velocity_body":
                vx = params["vx"]
                vy = params["vy"]
                vz = params["vz"]
                duration = params["duration"]
                yaw_rate = params.get("yaw_rate", 0)
                estimated_distance = params.get("estimated_distance")

                print(
                    f"[MOVEMENT] Executing move (body): vx={vx:.2f} m/s, vy={vy:.2f} m/s, "
                    f"vz={vz:.2f} m/s (DOWN+/UP-), yaw_rate={yaw_rate:.1f} deg/s, duration={duration:.2f}s"
                )

                yaw_mode = airsim.YawMode(is_rate=True, yaw_or_rate=yaw_rate)
                start_position = self._get_position_tuple()

                self.client.moveByVelocityBodyFrameAsync(
                    vx,
                    vy,
                    vz,
                    duration,
                    airsim.DrivetrainType.MaxDegreeOfFreedom,
                    yaw_mode,
                ).join()

                self.client.hoverAsync().join()
                if estimated_distance is not None:
                    actual_distance = self._compute_displacement(start_position)
                    if actual_distance is not None:
                        self.action_projector.update_relative_depth_from_odom(
                            actual_distance=actual_distance,
                            estimated_distance=float(estimated_distance),
                        )

        except Exception as e:
            print(f"Command execution failed: {e}")
            import traceback

            traceback.print_exc()

    def wait_for_queue_empty(self, timeout=30, debug=False):
        """Wait until queued and in-flight commands are all completed."""
        start_time = time.time()
        if debug:
            print(
                "Controller wait start: "
                f"queue_size={self.action_queue.qsize()}, "
                f"unfinished_tasks={self.action_queue.unfinished_tasks}"
            )

        while self.action_queue.unfinished_tasks > 0:
            if self.manual_stop_requested:
                if debug:
                    print("Controller wait interrupted by manual stop request")
                return False

            if debug:
                print(
                    "Controller still busy: "
                    f"queue_size={self.action_queue.qsize()}, "
                    f"unfinished_tasks={self.action_queue.unfinished_tasks}"
                )

            remaining = timeout - (time.time() - start_time)
            if remaining <= 0:
                print("Warning: Timed out waiting for controller to become idle")
                return False
            time.sleep(0.1)

        if debug:
            print(f"Controller idle after {time.time() - start_time:.2f} seconds")
        return True

    def execute_action(self, command_tuple):
        """Add action to queue."""
        self.action_queue.put(command_tuple)

    def stop(self, land=True, skip_hover=False):
        """Stop the control thread and optionally land/reset the drone."""
        self.running = False
        if hasattr(self, "key_listener") and self.key_listener.is_alive():
            self.key_listener.stop()
        if self.control_thread.is_alive():
            self.control_thread.join()

        if not skip_hover:
            self._safe_hover()
        if land:
            self._safe_land()
        else:
            self._safe_disarm_and_release()

    def hover(self):
        """Force the drone to hold position."""
        self._safe_hover()

    def is_manual_stop_requested(self):
        return self.manual_stop_requested

    def request_manual_stop(self):
        if self.manual_stop_requested:
            return

        self.manual_stop_requested = True
        self.goal_hovered = True
        print("\n[MANUAL STOP] Stop requested by user (key: E)")
        self.clear_action_queue()

        try:
            self.client.cancelLastTask()
            print("[MANUAL STOP] Requested AirSim to cancel current task")
        except Exception as e:
            print(f"[MANUAL STOP] cancelLastTask unavailable or failed: {e}")

        try:
            self.client.moveByVelocityBodyFrameAsync(
                0,
                0,
                0,
                0.1,
                airsim.DrivetrainType.MaxDegreeOfFreedom,
                airsim.YawMode(is_rate=True, yaw_or_rate=0),
            ).join()
        except Exception as e:
            print(f"[MANUAL STOP] Zero-velocity stop command failed: {e}")

        self._safe_hover()

    def takeoff(self):
        """Take off the drone."""
        print("Taking off...")
        self.client.takeoffAsync().join()
        print("Takeoff complete")

    def process_spatial_command(self, current_frame, instruction: str, depth_map=None):
        """Process command using spatial understanding plus local depth."""
        try:
            self.goal_reached = False
            self.goal_hovered = False
            actions = self.action_projector.get_vlm_points(
                current_frame, instruction, depth_map=depth_map
            )

            if not actions:
                return "No valid actions identified"

            response_text = "\n=== SINGLE ACTION MODE ===\n"

            action = actions[0]
            if action is None:
                return "No valid action"

            response_text += (
                f"\nMoving: ({action.dx:.2f}, {action.dy:.2f}, {action.dz:.2f})"
            )
            if hasattr(action, "projection_depth"):
                depth_unit = getattr(action, "depth_unit", "m")
                depth_mode = getattr(action, "depth_mode", "relative")
                response_text += (
                    f"\nProjection Depth: {depth_mode} depth map -> {action.projection_depth:.2f}{depth_unit}"
                )

            if self._update_goal_reached(action):
                response_text += (
                    f"\nGoal Check: satisfied {self.goal_reached_streak}/{self.goal_hold_frames} frames"
                )
                response_text += "\nGoal Reached: stopping closed-loop navigation"
                self.hover()
                self.goal_hovered = True
                return response_text

            self._execute_spatial_action(action, quiet=True)
            return response_text

        except Exception as e:
            print(f"Error: {e}")
            return "Error processing command"

    def _update_goal_reached(self, action: ActionPoint) -> bool:
        """Track whether the target has been reached across consecutive frames."""
        if not self.goal_stop_enabled:
            self.goal_reached_streak = 0
            return False

        if not hasattr(action, "projection_depth"):
            self.goal_reached_streak = 0
            return False

        center_x = self.image_width / 2
        center_y = self.image_height / 2
        offset_x = abs(action.screen_x - center_x)
        offset_y = abs(action.screen_y - center_y)

        centered = (
            offset_x <= self.goal_center_tolerance_px
            and offset_y <= self.goal_center_tolerance_px
        )
        close_enough = action.projection_depth <= self.goal_depth_threshold

        print(
            "[GOAL CHECK] "
            f"offset=({offset_x:.1f}, {offset_y:.1f}), "
            f"center_tol={self.goal_center_tolerance_px}, "
            f"projection_depth={action.projection_depth:.2f}, "
            f"depth_threshold={self.goal_depth_threshold:.2f}"
        )

        if centered and close_enough:
            self.goal_reached_streak += 1
            print(
                f"[GOAL CHECK] Goal condition satisfied ({self.goal_reached_streak}/{self.goal_hold_frames})"
            )
        else:
            if self.goal_reached_streak > 0:
                print("[GOAL CHECK] Goal condition lost; resetting streak.")
            self.goal_reached_streak = 0

        self.goal_reached = self.goal_reached_streak >= self.goal_hold_frames
        return self.goal_reached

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

    def _execute_spatial_action(self, action: ActionPoint, quiet: bool = False):
        """Execute a single spatial action."""
        commands = self.action_space.action_to_commands(action)

        for cmd_type, params in commands:
            if not quiet:
                print(f"Executing: {cmd_type} with {params}")
            self.execute_action((cmd_type, params))

    def clear_action_queue(self):
        """Clear pending commands so no more AI actions execute after a manual stop."""
        cleared = 0
        try:
            while True:
                self.action_queue.get_nowait()
                self.action_queue.task_done()
                cleared += 1
        except queue.Empty:
            pass
        except Exception as e:
            print(f"[MANUAL STOP] Failed while clearing action queue: {e}")

        if cleared > 0:
            print(f"[MANUAL STOP] Cleared {cleared} queued command(s)")

    def _on_key_press(self, key):
        try:
            if hasattr(key, "char") and key.char:
                if key.char.lower() == "e":
                    self.request_manual_stop()
        except Exception as e:
            print(f"[MANUAL STOP] Keyboard listener error: {e}")

    def _get_position_tuple(self):
        try:
            kinematics = self.client.getMultirotorState().kinematics_estimated
            position = kinematics.position
            return (float(position.x_val), float(position.y_val), float(position.z_val))
        except Exception as e:
            print(f"[ODOM] Failed to read start position: {e}")
            return None

    def _compute_displacement(self, start_position):
        if start_position is None:
            return None

        try:
            current_position = self._get_position_tuple()
            if current_position is None:
                return None

            dx = current_position[0] - start_position[0]
            dy = current_position[1] - start_position[1]
            dz = current_position[2] - start_position[2]
            distance = sqrt(dx * dx + dy * dy + dz * dz)
            print(
                f"[ODOM] start={start_position}, end={current_position}, actual_distance={distance:.2f}m"
            )
            return distance
        except Exception as e:
            print(f"[ODOM] Failed to compute displacement: {e}")
            return None
