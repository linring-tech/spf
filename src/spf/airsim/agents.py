import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..clients.vlm_client import VLMClient


def clamp(value, low, high):
    return max(low, min(high, value))


@dataclass
class BoundingBox:
    x: int
    y: int
    w: int
    h: int

    def center(self):
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    def area(self):
        return max(0, self.w) * max(0, self.h)

    def as_xywh(self):
        return (int(self.x), int(self.y), int(self.w), int(self.h))


@dataclass
class SharedNavigationState:
    instruction: str
    image_width: int
    image_height: int
    target_label: str = ""
    start_requested: bool = False
    stop_requested: bool = False
    manual_stop_requested: bool = False
    monitor_status: str = "CONTINUE"
    monitor_reason: str = "not_started"
    latest_frame_timestamp: float = 0.0
    latest_depth_timestamp: float = 0.0
    current_bbox: Optional[BoundingBox] = None
    tracker_confidence: float = 0.0
    tracker_status: str = "UNINITIALIZED"
    target_visible_ratio: float = 0.0
    target_depth_value: Optional[float] = None
    safe_heading_error: float = 0.0
    safe_forward_speed: float = 0.0
    safe_yaw_rate: float = 0.0
    decision_debug: str = "idle"
    last_seen_yaw_hint_deg: float = 0.0
    initialized_once: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


class TemplateTracker:
    """
    Lightweight local single-target tracker.

    This is a placeholder tracker for the new architecture so the full dual-agent
    loop can run before DaSiamRPN/NanoTrack weights are integrated.
    """

    def __init__(self, search_margin=90, min_score=0.25):
        self.search_margin = int(search_margin)
        self.min_score = float(min_score)
        self.initialized = False
        self.template = None
        self.bbox = None

    def initialize(self, frame, bbox: BoundingBox):
        x, y, w, h = bbox.as_xywh()
        patch = frame[y : y + h, x : x + w]
        if patch.size == 0:
            raise ValueError("Cannot initialize tracker with empty patch")

        self.template = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        self.bbox = bbox
        self.initialized = True

    def update(self, frame):
        if not self.initialized or self.template is None or self.bbox is None:
            return False, None, 0.0

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x, y, w, h = self.bbox.as_xywh()
        margin = self.search_margin

        x0 = max(0, x - margin)
        y0 = max(0, y - margin)
        x1 = min(gray.shape[1], x + w + margin)
        y1 = min(gray.shape[0], y + h + margin)

        search = gray[y0:y1, x0:x1]
        if search.shape[0] < h or search.shape[1] < w:
            return False, self.bbox, 0.0

        result = cv2.matchTemplate(search, self.template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        if max_val < self.min_score:
            return False, self.bbox, float(max_val)

        new_bbox = BoundingBox(
            x=x0 + max_loc[0],
            y=y0 + max_loc[1],
            w=w,
            h=h,
        )
        self.bbox = new_bbox
        return True, new_bbox, float(max_val)


class DaSiamRPNTracker:
    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self.initialized = False
        self.tracker = None
        self.bbox = None

    def initialize(self, frame, bbox: BoundingBox):
        params = cv2.TrackerDaSiamRPN_Params()
        params.model = str(self.model_dir / "dasiamrpn_model.onnx")
        params.kernel_cls1 = str(self.model_dir / "dasiamrpn_kernel_cls1.onnx")
        params.kernel_r1 = str(self.model_dir / "dasiamrpn_kernel_r1.onnx")

        for path_value in [params.model, params.kernel_cls1, params.kernel_r1]:
            if not Path(path_value).exists():
                raise FileNotFoundError(f"DaSiamRPN model file not found: {path_value}")

        self.tracker = cv2.TrackerDaSiamRPN_create(params)
        init_result = self.tracker.init(frame, bbox.as_xywh())
        if init_result is False:
            raise RuntimeError("DaSiamRPN tracker initialization failed")

        self.initialized = True
        self.bbox = bbox

    def update(self, frame):
        if not self.initialized or self.tracker is None:
            return False, None, 0.0

        ok, bbox = self.tracker.update(frame)
        if not ok:
            return False, self.bbox, 0.0

        x, y, w, h = bbox
        new_bbox = BoundingBox(
            x=max(0, int(round(x))),
            y=max(0, int(round(y))),
            w=max(1, int(round(w))),
            h=max(1, int(round(h))),
        )
        self.bbox = new_bbox
        return True, new_bbox, 1.0


def create_local_tracker(config):
    tracker_type = str(config.get("tracker_type", "dasiamrpn")).lower()
    if tracker_type == "dasiamrpn":
        model_dir = config.get("tracker_dasiamrpn_model_dir", "src/third_tool/DaSiamRPN")
        print(f"[Tracker] Using DaSiamRPN from {model_dir}")
        return DaSiamRPNTracker(model_dir=model_dir)

    print("[Tracker] Using template tracker fallback")
    return TemplateTracker(
        search_margin=int(config.get("tracker_search_margin_px", 90)),
        min_score=float(config.get("tracker_min_match_score", 0.25)),
    )


class AirSimMonitorAgent:
    def __init__(self, config):
        self.config = config
        self.enabled = bool(config.get("monitor_agent_enabled", True))
        self.period = max(float(config.get("monitor_period_sec", 2.0)), 0.5)
        self.bbox_expand_ratio = max(
            float(config.get("monitor_bbox_expand_ratio", 1.8)),
            1.0,
        )
        self.api_provider = config.get("api_provider", "openai")
        self.model_name = (config.get("model_name") or "").strip()
        self.vlm_client = None
        self._last_run_time = 0.0

        if self.enabled:
            self.vlm_client = VLMClient(self.api_provider, self._determine_model_name())

    def _determine_model_name(self):
        if self.model_name:
            return self.model_name
        if self.api_provider == "openai":
            return "google/gemini-2.5-flash"
        return "gemini-2.5-flash"

    def should_run(self):
        return self.enabled and (time.time() - self._last_run_time) >= self.period

    def assess(
        self,
        frame,
        instruction,
        bbox: Optional[BoundingBox],
        reference_crop=None,
        target_label="",
    ):
        self._last_run_time = time.time()

        if frame is None:
            return "LOST", "no_frame"

        if bbox is None:
            return "LOST", "no_bbox"

        monitor_bbox = self._expand_bbox_for_monitor(frame, bbox)
        monitor_image = self._build_monitor_image(frame, monitor_bbox, reference_crop)
        x, y, w, h = monitor_bbox.as_xywh()
        prompt = f"""You are a monitoring agent for drone navigation.

Task:
- The image contains two panels:
  - LEFT: the original target reference crop from initialization
  - RIGHT: the current camera frame with an expanded context box drawn in green around the tracked target
- Check whether the current tracked box still matches the SAME intended target.
- You are NOT allowed to return coordinates or boxes.
- Return exactly one JSON object in the format:
  {{"status": "CONTINUE" | "STOP" | "LOST", "reason": "short reason"}}

Instruction: {instruction}
Initial target label: {target_label or "unknown"}

Current tracked box (pixel xywh): [{x}, {y}, {w}, {h}]

Decision policy:
- CONTINUE: the tracked box still matches the same target and flight should continue
- STOP: the tracked box still matches the target, and the drone appears to have reached it or should stop now
- LOST: only use LOST when you are confident the tracked region no longer contains the same target, or the target is truly gone

Important judgment rules:
- Consider that the target may be very far away and appear much smaller than in the reference crop
- Consider that small partial occlusion is allowed
- If the target is still plausibly present but distant, tiny, blurry, or partly occluded, prefer CONTINUE instead of LOST
- Only return LOST when the target identity is clearly wrong or the target is clearly absent
"""

        response_text = self.vlm_client.generate_response(prompt, monitor_image)
        response_text = VLMClient.clean_response_text(response_text)

        try:
            data = json.loads(response_text)
            status = data.get("status", "LOST").upper()
            reason = data.get("reason", "no_reason")
            if status not in {"CONTINUE", "STOP", "LOST"}:
                status = "LOST"
            print(f"[MonitorAgent] status={status}, reason={reason}")
            return status, str(reason)
        except Exception as e:
            print(f"[MonitorAgent] Failed to parse response: {e}")
            print(response_text)
            return "LOST", "invalid_monitor_response"

    def _expand_bbox_for_monitor(self, frame, bbox: BoundingBox):
        height, width = frame.shape[:2]
        x, y, w, h = bbox.as_xywh()
        cx, cy = bbox.center()

        expanded_w = max(1, int(round(w * self.bbox_expand_ratio)))
        expanded_h = max(1, int(round(h * self.bbox_expand_ratio)))
        expanded_x = int(round(cx - expanded_w / 2.0))
        expanded_y = int(round(cy - expanded_h / 2.0))

        expanded_x = max(0, min(expanded_x, width - 1))
        expanded_y = max(0, min(expanded_y, height - 1))
        expanded_w = min(expanded_w, width - expanded_x)
        expanded_h = min(expanded_h, height - expanded_y)

        return BoundingBox(
            x=expanded_x,
            y=expanded_y,
            w=max(1, expanded_w),
            h=max(1, expanded_h),
        )

    def _build_monitor_image(self, frame, bbox: BoundingBox, reference_crop):
        annotated = frame.copy()
        x, y, w, h = bbox.as_xywh()
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(
            annotated,
            "Monitor context box",
            (max(10, x), max(30, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        if reference_crop is None or reference_crop.size == 0:
            reference_crop = np.zeros((256, 256, 3), dtype=np.uint8)
            cv2.putText(
                reference_crop,
                "No reference",
                (25, 128),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
            )

        target_height = annotated.shape[0]
        ref_scale = target_height / max(reference_crop.shape[0], 1)
        ref_width = max(1, int(reference_crop.shape[1] * ref_scale))
        reference_panel = cv2.resize(reference_crop, (ref_width, target_height))
        cv2.putText(
            reference_panel,
            "Initial target reference",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )

        separator = np.full((target_height, 16, 3), 40, dtype=np.uint8)
        return np.concatenate([reference_panel, separator, annotated], axis=1)


class AirSimDecisionAgent:
    def __init__(self, config, image_width, image_height):
        self.config = config
        self.image_width = image_width
        self.image_height = image_height
        self.period = max(float(config.get("decision_period", 1.0 / 30.0)), 0.02)
        self.max_forward_speed = float(config.get("local_max_forward_speed", 1.8))
        self.max_vertical_speed = float(config.get("local_max_vertical_speed", 0.6))
        self.max_yaw_rate_deg = float(config.get("local_max_yaw_rate_deg", 35.0))
        self.center_deadband_px = int(config.get("local_center_deadband_px", 30))
        self.target_stop_ratio = float(config.get("local_stop_bbox_ratio", 0.10))
        self.obstacle_depth_percentile = float(
            config.get("local_obstacle_depth_percentile", 70.0)
        )
        self.obstacle_block_threshold = float(
            config.get("local_obstacle_block_threshold", 0.45)
        )
        self.search_yaw_rate_deg = float(config.get("local_search_yaw_rate_deg", 20.0))
        self.search_direction = 1.0

    def compute_command(self, state: SharedNavigationState, depth_map):
        with state.lock:
            bbox = state.current_bbox
            tracker_status = state.tracker_status
            monitor_status = state.monitor_status

        if monitor_status == "STOP":
            return self._make_command("monitor_stop", 0.0, 0.0, 0.0)

        if bbox is None or tracker_status != "TRACKING":
            return self._make_command("search", 0.0, 0.0, self.search_yaw_rate_deg * self.search_direction)

        target_ratio = bbox.area() / float(max(self.image_width * self.image_height, 1))
        target_depth = self._sample_bbox_depth(depth_map, bbox)

        if target_ratio >= self.target_stop_ratio:
            return self._make_command("local_stop_bbox_ratio", 0.0, 0.0, 0.0)

        target_cx, target_cy = bbox.center()
        image_cx = self.image_width / 2.0
        image_cy = self.image_height / 2.0
        dx = target_cx - image_cx
        dy = target_cy - image_cy

        yaw_rate = 0.0
        if abs(dx) > self.center_deadband_px:
            yaw_rate = clamp(
                (dx / image_cx) * self.max_yaw_rate_deg,
                -self.max_yaw_rate_deg,
                self.max_yaw_rate_deg,
            )

        vz = 0.0
        if abs(dy) > self.center_deadband_px:
            vz = clamp(
                (dy / image_cy) * self.max_vertical_speed,
                -self.max_vertical_speed,
                self.max_vertical_speed,
            )

        obstacle_scale, safe_turn = self._compute_obstacle_avoidance(depth_map, bbox)
        forward_speed = self.max_forward_speed * obstacle_scale
        yaw_rate += safe_turn
        yaw_rate = clamp(yaw_rate, -self.max_yaw_rate_deg, self.max_yaw_rate_deg)

        return self._make_command(
            "track_target",
            forward_speed,
            -vz,
            yaw_rate,
            target_ratio=target_ratio,
            target_depth=target_depth,
        )

    def _compute_obstacle_avoidance(self, depth_map, bbox):
        if depth_map is None:
            return 0.5, 0.0

        height, width = depth_map.shape[:2]
        band_top = int(height * 0.30)
        band_bottom = int(height * 0.85)
        center_slice = depth_map[band_top:band_bottom, :]
        if center_slice.size == 0:
            return 0.4, 0.0

        thirds = np.array_split(center_slice, 3, axis=1)
        scores = [
            float(np.percentile(chunk, self.obstacle_depth_percentile))
            if chunk.size > 0
            else 0.0
            for chunk in thirds
        ]

        max_score = max(scores) if scores else 0.0
        if max_score <= 1e-6:
            return 0.2, 0.0

        normalized_scores = [score / max_score for score in scores]
        center_score = normalized_scores[1]

        obstacle_scale = clamp(center_score, 0.15, 1.0)
        best_index = int(np.argmax(scores))

        safe_turn = 0.0
        if center_score < self.obstacle_block_threshold:
            if best_index == 0:
                safe_turn = -self.max_yaw_rate_deg * 0.45
            elif best_index == 2:
                safe_turn = self.max_yaw_rate_deg * 0.45
            else:
                safe_turn = 0.0

        return obstacle_scale, safe_turn

    def _sample_bbox_depth(self, depth_map, bbox):
        if depth_map is None:
            return None

        x, y, w, h = bbox.as_xywh()
        x0 = clamp(int(x + 0.25 * w), 0, depth_map.shape[1] - 1)
        x1 = clamp(int(x + 0.75 * w), 0, depth_map.shape[1])
        y0 = clamp(int(y + 0.25 * h), 0, depth_map.shape[0] - 1)
        y1 = clamp(int(y + 0.75 * h), 0, depth_map.shape[0])
        patch = depth_map[y0:y1, x0:x1]
        if patch.size == 0:
            return None
        return float(np.percentile(patch, 60))

    def _make_command(self, debug_label, vx, vz, yaw_rate, **extra):
        command = {
            "debug": debug_label,
            "vx": float(vx),
            "vy": 0.0,
            "vz": float(vz),
            "yaw_rate": float(yaw_rate),
        }
        command.update(extra)
        return command
