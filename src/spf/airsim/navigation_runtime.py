import json
import os
import threading
import time

import cv2

from ..clients.vlm_client import VLMClient
from .agents import (
    AirSimDecisionAgent,
    AirSimMonitorAgent,
    BoundingBox,
    SharedNavigationState,
    create_local_tracker,
)


class AirSimNavigationRuntime:
    def __init__(self, controller, depth_runtime, config, image_width, image_height):
        self.controller = controller
        self.depth_runtime = depth_runtime
        self.config = config
        self.image_width = image_width
        self.image_height = image_height

        self.state = SharedNavigationState(
            instruction="",
            image_width=image_width,
            image_height=image_height,
        )

        self.decision_agent = AirSimDecisionAgent(
            config=config,
            image_width=image_width,
            image_height=image_height,
        )
        self.monitor_agent = AirSimMonitorAgent(config=config)
        self.tracker = create_local_tracker(config)
        self.reference_crop = None

        self.use_async_monitor = bool(config.get("monitor_agent_enabled", True))
        self.show_debug_window = bool(config.get("show_navigation_debug_window", True))
        self.decision_period = self.decision_agent.period
        self.tracker_period = max(float(config.get("tracker_period_sec", 0.015)), 0.01)
        self.tracker_max_consecutive_failures = max(
            int(config.get("tracker_max_consecutive_failures", 6)),
            1,
        )
        self.visualization_dir = config.get(
            "navigation_visualization_dir",
            os.path.join("action_visualizations", time.strftime("%Y%m%d_%H%M%S")),
        )
        os.makedirs(self.visualization_dir, exist_ok=True)
        self.visualization_save_interval_sec = max(
            float(config.get("visualization_save_interval_sec", 1.0)),
            0.1,
        )
        self.running = False
        self._decision_thread = None
        self._tracker_thread = None
        self._monitor_thread = None
        self._main_lock = threading.Lock()
        self._last_visualization_save_time = 0.0

        self.vlm_client = VLMClient(
            config.get("api_provider", "openai"),
            self._determine_model_name(),
        )

    def _determine_model_name(self):
        custom_model = (self.config.get("model_name") or "").strip()
        if custom_model:
            return custom_model
        if self.config.get("api_provider", "openai") == "openai":
            return "google/gemini-2.5-flash"
        return "gemini-2.5-flash"

    def initialize_target(self, instruction):
        frame, _, _ = self.depth_runtime.get_latest()
        if frame is None:
            raise RuntimeError("No frame available for target initialization")

        bbox, target_label = self._request_initial_bbox(frame, instruction)
        self.reference_crop = self._extract_reference_crop(frame, bbox)
        self.tracker.initialize(frame, bbox)
        self._save_initial_bbox_visualization(frame, bbox, target_label)

        with self.state.lock:
            self.state.instruction = instruction
            self.state.target_label = target_label
            self.state.current_bbox = bbox
            self.state.tracker_status = "TRACKING"
            self.state.tracker_confidence = 1.0
            self.state.monitor_status = "CONTINUE"
            self.state.monitor_reason = "initialized"
            self.state.start_requested = True
            self.state.tracker_failure_count = 0
            self.state.initialized_once = True
            self.state.altitude_hold_target_z = self.controller.get_odometry()["position"][2]

        print(
            "[NavigationRuntime] Initialized target bbox: "
            f"(x={bbox.x}, y={bbox.y}, w={bbox.w}, h={bbox.h}), "
            f"label={target_label}"
        )

    def start(self):
        if self.running:
            return

        self.running = True
        self._decision_thread = threading.Thread(
            target=self._decision_loop,
            name="airsim-decision-agent",
            daemon=True,
        )
        self._tracker_thread = threading.Thread(
            target=self._tracker_loop,
            name="airsim-tracker-agent",
            daemon=True,
        )
        self._decision_thread.start()
        self._tracker_thread.start()

        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            name="airsim-monitor-agent",
            daemon=True,
        )
        self._monitor_thread.start()

    def stop(self):
        self.running = False
        if self._decision_thread and self._decision_thread.is_alive():
            self._decision_thread.join(timeout=2.0)
        if self._tracker_thread and self._tracker_thread.is_alive():
            self._tracker_thread.join(timeout=2.0)
        if self._monitor_thread and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=2.0)
        if self.show_debug_window:
            try:
                cv2.destroyWindow("AirSim Navigation Debug")
            except cv2.error:
                pass

    def should_stop(self):
        with self.state.lock:
            return (
                self.state.stop_requested
                or self.state.manual_stop_requested
                or self.state.monitor_status == "STOP"
            )

    def get_status_snapshot(self):
        with self.state.lock:
            return {
                "tracker_status": self.state.tracker_status,
                "tracker_confidence": self.state.tracker_confidence,
                "monitor_status": self.state.monitor_status,
                "monitor_reason": self.state.monitor_reason,
                "decision_debug": self.state.decision_debug,
                "target_visible_ratio": self.state.target_visible_ratio,
                "target_depth_value": self.state.target_depth_value,
            }

    def notify_manual_stop(self):
        with self.state.lock:
            self.state.manual_stop_requested = True
            self.state.stop_requested = True
            self.state.stop_reason = "manual_stop"

    def _decision_loop(self):
        while self.running and not self.controller.is_manual_stop_requested():
            started_at = time.time()
            frame, depth_map, frame_timestamp = self.depth_runtime.get_latest()

            if frame is None:
                time.sleep(self.decision_period)
                continue

            command = self.decision_agent.compute_command(self.state, depth_map)
            self._apply_local_stop_conditions(command)
            self._publish_decision(command, depth_map)

            if self.show_debug_window:
                self._render_debug(frame, depth_map, command)
            self._maybe_save_tracking_visualization(frame, command)

            elapsed = time.time() - started_at
            time.sleep(max(0.0, self.decision_period - elapsed))

    def _tracker_loop(self):
        while self.running and not self.controller.is_manual_stop_requested():
            started_at = time.time()
            frame, frame_timestamp = self.depth_runtime.get_latest_frame_packet()

            if frame is not None:
                self._update_tracker(frame, frame_timestamp)

            elapsed = time.time() - started_at
            time.sleep(max(0.0, self.tracker_period - elapsed))

    def _monitor_loop(self):
        while self.running and not self.controller.is_manual_stop_requested():
            if not self.monitor_agent.should_run():
                time.sleep(0.05)
                continue

            frame, _, _ = self.depth_runtime.get_latest()
            with self.state.lock:
                instruction = self.state.instruction
                bbox = self.state.current_bbox
                tracker_status = self.state.tracker_status
                target_label = self.state.target_label

            if tracker_status != "TRACKING":
                status, reason = "LOST", "tracker_not_tracking"
            else:
                status, reason = self.monitor_agent.assess(
                    frame=frame,
                    instruction=instruction,
                    bbox=bbox,
                    reference_crop=self.reference_crop,
                    target_label=target_label,
                )

            with self.state.lock:
                self.state.monitor_status = status
                self.state.monitor_reason = reason
                if status in {"STOP", "LOST"}:
                    self.state.stop_requested = True
                    self.state.stop_reason = f"monitor_{status.lower()}:{reason}"

            if status in {"STOP", "LOST"}:
                print(f"[NavigationRuntime] Monitor requested {status}: {reason}")
                self.controller.stop_motion_immediately()

            time.sleep(0.01)

    def _update_tracker(self, frame, frame_timestamp):
        ok, bbox, score = self.tracker.update(frame)

        with self.state.lock:
            self.state.latest_frame_timestamp = frame_timestamp

            if not ok or bbox is None:
                self.state.tracker_failure_count += 1
                self.state.tracker_confidence = float(score)
                if self.state.tracker_failure_count >= self.tracker_max_consecutive_failures:
                    self.state.tracker_status = "LOST"
                    self.state.current_bbox = None
                    self.state.stop_requested = True
                    self.state.monitor_status = "LOST"
                    self.state.monitor_reason = "tracker_update_failed"
                    self.state.stop_reason = f"tracker_update_failed:{score:.3f}"
                return

            self.state.tracker_failure_count = 0
            self.state.current_bbox = bbox
            self.state.tracker_status = "TRACKING"
            self.state.tracker_confidence = float(score)
            self.state.target_visible_ratio = bbox.area() / float(
                max(self.image_width * self.image_height, 1)
            )
            center_x, _ = bbox.center()
            self.state.last_seen_yaw_hint_deg = (
                ((center_x - self.image_width / 2.0) / (self.image_width / 2.0)) * 35.0
            )

    def _apply_local_stop_conditions(self, command):
        debug = command.get("debug", "")
        if debug.startswith("local_stop") or debug == "monitor_stop":
            with self.state.lock:
                self.state.stop_requested = True
                self.state.monitor_status = "STOP"
                self.state.monitor_reason = debug
                self.state.stop_reason = f"decision_{debug}"

    def _publish_decision(self, command, depth_map):
        odometry = self.controller.get_odometry()
        corrected_vz = self._apply_altitude_hold_to_command(command, odometry)

        with self.state.lock:
            self.state.decision_debug = command.get("debug", "unknown")
            self.state.safe_forward_speed = command.get("vx", 0.0)
            self.state.safe_yaw_rate = command.get("yaw_rate", 0.0)
            self.state.target_depth_value = command.get("target_depth")
            stop_requested = self.state.stop_requested
            stop_reason = self.state.stop_reason

        if stop_requested or self.controller.is_manual_stop_requested():
            if stop_requested:
                print(f"[NavigationRuntime] stop_motion_immediately reason={stop_reason}")
            self.controller.stop_motion_immediately()
            return

        self.controller.send_body_velocity(
            command.get("vx", 0.0),
            command.get("vy", 0.0),
            corrected_vz,
            yaw_rate=command.get("yaw_rate", 0.0),
            duration=self.decision_period,
        )

    def _render_debug(self, frame, depth_map, command):
        debug = frame.copy()

        with self.state.lock:
            bbox = self.state.current_bbox
            tracker_status = self.state.tracker_status
            tracker_confidence = self.state.tracker_confidence
            tracker_failure_count = self.state.tracker_failure_count
            monitor_status = self.state.monitor_status
            decision_debug = self.state.decision_debug
            target_depth = self.state.target_depth_value
            stop_reason = self.state.stop_reason
            altitude_hold_target_z = self.state.altitude_hold_target_z

        frame_ts, depth_ts = self.depth_runtime.get_timestamps()
        depth_lag = max(0.0, frame_ts - depth_ts) if frame_ts > 0.0 and depth_ts > 0.0 else 0.0

        if bbox is not None:
            x, y, w, h = bbox.as_xywh()
            cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 255, 0), 2)

        lines = [
            f"tracker={tracker_status} ({tracker_confidence:.2f}) fail={tracker_failure_count}",
            f"monitor={monitor_status}",
            f"decision={decision_debug}",
            f"cmd: vx={command.get('vx', 0.0):.2f}, vz={command.get('vz', 0.0):.2f}, yaw={command.get('yaw_rate', 0.0):.1f}",
            f"depth_lag={depth_lag * 1000.0:.0f}ms",
            f"stop_reason={stop_reason}",
        ]
        if altitude_hold_target_z is not None:
            lines.append(f"alt_hold_z={altitude_hold_target_z:.2f}")
        if "center_clearance" in command:
            lines.append(
                "clear="
                f"L{command.get('left_clearance', 0.0):.2f} "
                f"C{command.get('center_clearance', 0.0):.2f} "
                f"R{command.get('right_clearance', 0.0):.2f} "
                f"U{command.get('upper_clearance', 0.0):.2f} "
                f"D{command.get('lower_clearance', 0.0):.2f}"
            )
            lines.append(
                "bias="
                f"h{command.get('horizontal_bias', 0.0):.2f} "
                f"vz={command.get('vertical_bias', 0.0):.2f} "
                f"fwd={command.get('forward_scale', 0.0):.2f}"
            )
        if "grid_scores" in command:
            lines.append(f"grid_scores={command.get('grid_scores')}")
        if target_depth is not None:
            lines.append(f"target_depth={target_depth:.3f} rel")
        if command.get("target_proximity") is not None:
            lines.append(
                "target_proximity="
                f"{command.get('target_proximity', 0.0):.2f} "
                f"ratio={command.get('target_depth_ratio', 0.0):.2f}"
            )

        y0 = 30
        for line in lines:
            cv2.putText(
                debug,
                line,
                (10, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            y0 += 26

        cv2.imshow("AirSim Navigation Debug", debug)
        cv2.waitKey(1)

    def _request_initial_bbox(self, frame, instruction):
        prompt = f"""
Task: Locate the ONE AND ONLY target described in the instruction.
Role: Drone target detector, output the target center point and target size.

Instruction: {instruction}

Rules (STRICT):
1. Only 1 target, ignore all other objects/background
2. Output the TARGET CENTER as "point": [cx, cy]
3. Output the TARGET SIZE as "size": [w, h]
4. All four numbers use a 0-1000 normalized scale
5. cx: 0-1000 scale (500=center, >500=right, <500=left)
6. cy: 0-1000 scale (lower values=higher in image/sky)
7. w: 0-1000 scale relative to image width
8. h: 0-1000 scale relative to image height
9. The point must be precisely at the target center, and the size must be as tight as possible
10. Output ONLY this exact JSON: [{{"point": [cx, cy], "size": [w, h], "label": "target_name"}}]
11. No extra text, no explanations
"""

        response_text = self.vlm_client.generate_response(prompt, frame)
        response_text = VLMClient.clean_response_text(response_text)
        print("\nINITIAL TARGET RESPONSE:")
        print(response_text)

        data = json.loads(response_text)
        if not data:
            raise ValueError("No bbox returned by initialization VLM")

        point_raw = data[0]["point"]
        size_raw = data[0]["size"]
        target_label = str(data[0].get("label", "")).strip()
        cx_norm, cy_norm = [int(round(float(v))) for v in point_raw]
        w_norm, h_norm = [int(round(float(v))) for v in size_raw]

        cx_norm = max(0, min(cx_norm, 1000))
        cy_norm = max(0, min(cy_norm, 1000))
        w_norm = max(1, min(w_norm, 1000))
        h_norm = max(1, min(h_norm, 1000))

        cx = int((cx_norm / 1000.0) * self.image_width)
        cy = int((cy_norm / 1000.0) * self.image_height)
        w = max(10, int((w_norm / 1000.0) * self.image_width))
        h = max(10, int((h_norm / 1000.0) * self.image_height))

        x = int(round(cx - (w / 2.0)))
        y = int(round(cy - (h / 2.0)))
        x = max(0, min(x, self.image_width - 1))
        y = max(0, min(y, self.image_height - 1))
        w = min(w, self.image_width - x)
        h = min(h, self.image_height - y)

        return BoundingBox(x=x, y=y, w=w, h=h), target_label

    def _extract_reference_crop(self, frame, bbox: BoundingBox):
        x, y, w, h = bbox.as_xywh()
        crop = frame[y : y + h, x : x + w]
        if crop.size == 0:
            return None
        return crop.copy()

    def _save_initial_bbox_visualization(self, frame, bbox: BoundingBox, target_label):
        image = frame.copy()
        x, y, w, h = bbox.as_xywh()
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(
            image,
            f"init bbox: {target_label or 'target'}",
            (max(10, x), max(30, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        save_path = os.path.join(self.visualization_dir, "init_bbox.jpg")
        cv2.imwrite(save_path, image)
        print(f"[NavigationRuntime] Saved init bbox visualization: {save_path}")

    def _maybe_save_tracking_visualization(self, frame, command):
        now = time.time()
        if (now - self._last_visualization_save_time) < self.visualization_save_interval_sec:
            return

        image = frame.copy()
        with self.state.lock:
            bbox = self.state.current_bbox
            tracker_status = self.state.tracker_status
            tracker_confidence = self.state.tracker_confidence
            tracker_failure_count = self.state.tracker_failure_count
            monitor_status = self.state.monitor_status
            decision_debug = self.state.decision_debug
            target_depth = self.state.target_depth_value
            stop_reason = self.state.stop_reason
            altitude_hold_target_z = self.state.altitude_hold_target_z

        frame_ts, depth_ts = self.depth_runtime.get_timestamps()
        depth_lag = max(0.0, frame_ts - depth_ts) if frame_ts > 0.0 and depth_ts > 0.0 else 0.0

        if bbox is not None:
            x, y, w, h = bbox.as_xywh()
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

        lines = [
            f"tracker={tracker_status} ({tracker_confidence:.2f}) fail={tracker_failure_count}",
            f"monitor={monitor_status}",
            f"decision={decision_debug}",
            f"cmd: vx={command.get('vx', 0.0):.2f}, vz={command.get('vz', 0.0):.2f}, yaw={command.get('yaw_rate', 0.0):.1f}",
            f"depth_lag={depth_lag * 1000.0:.0f}ms",
            f"stop_reason={stop_reason}",
        ]
        if altitude_hold_target_z is not None:
            lines.append(f"alt_hold_z={altitude_hold_target_z:.2f}")
        if "center_clearance" in command:
            lines.append(
                "clear="
                f"L{command.get('left_clearance', 0.0):.2f} "
                f"C{command.get('center_clearance', 0.0):.2f} "
                f"R{command.get('right_clearance', 0.0):.2f} "
                f"U{command.get('upper_clearance', 0.0):.2f} "
                f"D{command.get('lower_clearance', 0.0):.2f}"
            )
            lines.append(
                "bias="
                f"h{command.get('horizontal_bias', 0.0):.2f} "
                f"vz={command.get('vertical_bias', 0.0):.2f} "
                f"fwd={command.get('forward_scale', 0.0):.2f}"
            )
        if "grid_scores" in command:
            lines.append(f"grid_scores={command.get('grid_scores')}")
        if target_depth is not None:
            lines.append(f"target_depth={target_depth:.3f} rel")
        if command.get("target_proximity") is not None:
            lines.append(
                "target_proximity="
                f"{command.get('target_proximity', 0.0):.2f} "
                f"ratio={command.get('target_depth_ratio', 0.0):.2f}"
            )

        y0 = 30
        for line in lines:
            cv2.putText(
                image,
                line,
                (10, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            y0 += 26

        filename = time.strftime("track_%Y%m%d_%H%M%S.jpg")
        save_path = os.path.join(self.visualization_dir, filename)
        cv2.imwrite(save_path, image)
        self._last_visualization_save_time = now

    def _apply_altitude_hold_to_command(self, command, odometry):
        with self.state.lock:
            altitude_hold_target_z = self.state.altitude_hold_target_z

        commanded_vz = float(command.get("vz", 0.0))
        if altitude_hold_target_z is None:
            return commanded_vz

        current_z = float(odometry["position"][2])
        z_error = altitude_hold_target_z - current_z
        deadband = float(self.config.get("altitude_hold_deadband_m", 0.08))
        gain = float(self.config.get("altitude_hold_gain", 0.7))
        max_correction = float(self.config.get("altitude_hold_max_correction", 0.18))

        if abs(z_error) < deadband:
            return commanded_vz

        correction = max(-max_correction, min(max_correction, gain * z_error))
        max_vertical_speed = float(self.config.get("local_max_vertical_speed", 0.6))
        corrected_vz = commanded_vz + correction
        return max(-max_vertical_speed, min(max_vertical_speed, corrected_vz))
