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
            self.state.initialized_once = True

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
        self._decision_thread.start()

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

    def _decision_loop(self):
        while self.running and not self.controller.is_manual_stop_requested():
            started_at = time.time()
            frame, depth_map, frame_timestamp = self.depth_runtime.get_latest()

            if frame is None:
                time.sleep(self.decision_period)
                continue

            self._update_tracker(frame, frame_timestamp)
            command = self.decision_agent.compute_command(self.state, depth_map)
            self._apply_local_stop_conditions(command)
            self._publish_decision(command, depth_map)

            if self.show_debug_window:
                self._render_debug(frame, depth_map, command)
            self._maybe_save_tracking_visualization(frame, command)

            elapsed = time.time() - started_at
            time.sleep(max(0.0, self.decision_period - elapsed))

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

            if status in {"STOP", "LOST"}:
                print(f"[NavigationRuntime] Monitor requested {status}: {reason}")
                self.controller.stop_motion_immediately()

            time.sleep(0.01)

    def _update_tracker(self, frame, frame_timestamp):
        ok, bbox, score = self.tracker.update(frame)

        with self.state.lock:
            self.state.latest_frame_timestamp = frame_timestamp

            if not ok or bbox is None:
                self.state.tracker_status = "LOST"
                self.state.tracker_confidence = float(score)
                self.state.current_bbox = None
                self.state.stop_requested = True
                self.state.monitor_status = "LOST"
                self.state.monitor_reason = "tracker_update_failed"
                return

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

    def _publish_decision(self, command, depth_map):
        with self.state.lock:
            self.state.decision_debug = command.get("debug", "unknown")
            self.state.safe_forward_speed = command.get("vx", 0.0)
            self.state.safe_yaw_rate = command.get("yaw_rate", 0.0)
            self.state.target_depth_value = command.get("target_depth")
            stop_requested = self.state.stop_requested

        if stop_requested or self.controller.is_manual_stop_requested():
            self.controller.stop_motion_immediately()
            return

        self.controller.send_body_velocity(
            command.get("vx", 0.0),
            command.get("vy", 0.0),
            command.get("vz", 0.0),
            yaw_rate=command.get("yaw_rate", 0.0),
            duration=self.decision_period,
        )

    def _render_debug(self, frame, depth_map, command):
        debug = frame.copy()

        with self.state.lock:
            bbox = self.state.current_bbox
            tracker_status = self.state.tracker_status
            tracker_confidence = self.state.tracker_confidence
            monitor_status = self.state.monitor_status
            decision_debug = self.state.decision_debug
            target_depth = self.state.target_depth_value

        if bbox is not None:
            x, y, w, h = bbox.as_xywh()
            cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 255, 0), 2)

        lines = [
            f"tracker={tracker_status} ({tracker_confidence:.2f})",
            f"monitor={monitor_status}",
            f"decision={decision_debug}",
            f"cmd: vx={command.get('vx', 0.0):.2f}, vz={command.get('vz', 0.0):.2f}, yaw={command.get('yaw_rate', 0.0):.1f}",
        ]
        if target_depth is not None:
            lines.append(f"target_depth={target_depth:.3f} rel")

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
Role: Drone target detector, output a tight bounding box for the target.

Instruction: {instruction}
Image size: width={self.image_width} px, height={self.image_height} px

Rules (STRICT):
1. Only 1 target, ignore all other objects/background
2. bbox format must be [x, y, w, h] in PIXELS
3. x, y are the TOP-LEFT pixel coordinates of the box
4. w, h are WIDTH and HEIGHT in pixels
5. x increases left-to-right, y increases top-to-bottom
6. The box must be as tight as possible with no extra background
7. Output ONLY this exact JSON: [{{"bbox": [x, y, w, h], "label": "target_name"}}]
8. No extra text, no explanations
"""

        response_text = self.vlm_client.generate_response(prompt, frame)
        response_text = VLMClient.clean_response_text(response_text)
        print("\nINITIAL TARGET RESPONSE:")
        print(response_text)

        data = json.loads(response_text)
        if not data:
            raise ValueError("No bbox returned by initialization VLM")

        bbox_raw = data[0]["bbox"]
        target_label = str(data[0].get("label", "")).strip()
        x, y, w, h = [int(round(float(v))) for v in bbox_raw]

        x = max(0, min(x, self.image_width - 1))
        y = max(0, min(y, self.image_height - 1))
        w = max(10, w)
        h = max(10, h)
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
            monitor_status = self.state.monitor_status
            decision_debug = self.state.decision_debug
            target_depth = self.state.target_depth_value

        if bbox is not None:
            x, y, w, h = bbox.as_xywh()
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

        lines = [
            f"tracker={tracker_status} ({tracker_confidence:.2f})",
            f"monitor={monitor_status}",
            f"decision={decision_debug}",
            f"cmd: vx={command.get('vx', 0.0):.2f}, vz={command.get('vz', 0.0):.2f}, yaw={command.get('yaw_rate', 0.0):.1f}",
        ]
        if target_depth is not None:
            lines.append(f"target_depth={target_depth:.3f} rel")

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
