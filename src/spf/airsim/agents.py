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
    stop_reason: str = "none"
    altitude_hold_target_z: Optional[float] = None
    tracker_failure_count: int = 0
    smoothed_forward_scale: float = 0.45
    smoothed_yaw_bias_deg: float = 0.0
    smoothed_vertical_bias: float = 0.0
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
        self.depth_relative_mode = str(config.get("depth_relative_mode", "larger_is_closer"))
        self.depth_band_top_ratio = float(config.get("depth_band_top_ratio", 0.28))
        self.depth_band_bottom_ratio = float(config.get("depth_band_bottom_ratio", 0.82))
        self.depth_far_percentile = float(config.get("depth_far_percentile", 75.0))
        self.depth_near_threshold = float(config.get("depth_near_threshold", 0.32))
        self.avoidance_min_forward_scale = float(config.get("avoidance_min_forward_scale", 0.22))
        self.avoidance_clear_forward_scale = float(config.get("avoidance_clear_forward_scale", 0.85))
        self.avoidance_turn_gain = float(config.get("avoidance_turn_gain", 0.85))
        self.avoidance_vertical_gain = float(config.get("avoidance_vertical_gain", 0.70))
        self.avoidance_vertical_activation = float(config.get("avoidance_vertical_activation", 0.18))
        self.target_yaw_mix = float(config.get("target_yaw_mix", 0.65))
        self.target_forward_mix = float(config.get("target_forward_mix", 0.35))
        self.upward_clear_bias = float(config.get("upward_clear_bias", 0.06))
        self.downward_clear_bias = float(config.get("downward_clear_bias", -0.02))
        self.command_smoothing_alpha = float(config.get("command_smoothing_alpha", 0.35))
        self.forward_scale_decel_limit = float(config.get("forward_scale_decel_limit", 0.12))
        self.forward_scale_accel_limit = float(config.get("forward_scale_accel_limit", 0.18))
        self.yaw_bias_smoothing_alpha = float(config.get("yaw_bias_smoothing_alpha", 0.45))
        self.vertical_bias_smoothing_alpha = float(config.get("vertical_bias_smoothing_alpha", 0.40))
        self.target_proximity_slowdown_threshold = float(
            config.get("target_proximity_slowdown_threshold", 0.72)
        )
        self.target_proximity_stop_threshold = float(
            config.get("target_proximity_stop_threshold", 0.90)
        )
        self.target_stop_min_ratio = float(
            config.get("target_stop_min_ratio", 0.005)
        )
        self.target_stop_max_center_offset_ratio = float(
            config.get("target_stop_max_center_offset_ratio", 0.40)
        )
        self.target_depth_global_low_percentile = float(
            config.get("target_depth_global_low_percentile", 55.0)
        )
        self.target_depth_global_high_percentile = float(
            config.get("target_depth_global_high_percentile", 92.0)
        )
        self.target_depth_ratio_cap = float(config.get("target_depth_ratio_cap", 3.0))
        self.target_depth_context_scale = float(
            config.get("target_depth_context_scale", 1.8)
        )
        self.target_depth_sample_percentile = float(
            config.get("target_depth_sample_percentile", 78.0)
        )

    def compute_command(self, state: SharedNavigationState, depth_map):
        with state.lock:
            bbox = state.current_bbox
            tracker_status = state.tracker_status
            monitor_status = state.monitor_status
            prev_forward_scale = state.smoothed_forward_scale
            prev_yaw_bias_deg = state.smoothed_yaw_bias_deg
            prev_vertical_bias = state.smoothed_vertical_bias

        if monitor_status == "STOP":
            return self._make_command("monitor_stop", 0.0, 0.0, 0.0)

        if bbox is None or tracker_status != "TRACKING":
            return self._make_command("search", 0.0, 0.0, self.search_yaw_rate_deg * self.search_direction)

        target_ratio = bbox.area() / float(max(self.image_width * self.image_height, 1))
        target_depth = self._sample_bbox_depth(depth_map, bbox)
        target_proximity = self._estimate_target_proximity(depth_map, bbox, target_depth)

        if target_ratio >= self.target_stop_ratio:
            return self._make_command("local_stop_bbox_ratio", 0.0, 0.0, 0.0)

        target_cx, _ = bbox.center()
        image_cx = self.image_width / 2.0
        dx = target_cx - image_cx
        target_center_offset_norm = abs(dx) / max(image_cx, 1.0)

        if (
            target_proximity["score"] is not None
            and target_ratio >= self.target_stop_min_ratio
            and target_center_offset_norm <= self.target_stop_max_center_offset_ratio
            and target_proximity["score"] >= self.target_proximity_stop_threshold
        ):
            return self._make_command(
                "local_stop_target_proximity",
                0.0,
                0.0,
                0.0,
                target_ratio=target_ratio,
                target_depth=target_depth,
                target_proximity=target_proximity["score"],
                target_depth_ratio=target_proximity["ratio"],
                target_center_offset_norm=target_center_offset_norm,
            )

        avoidance = self._compute_directional_avoidance(depth_map, bbox)
        raw_forward_scale = self._apply_target_proximity_slowdown(
            avoidance["forward_scale"],
            target_proximity["score"],
            target_center_offset_norm,
        )
        forward_scale = self._smooth_forward_scale(prev_forward_scale, raw_forward_scale)
        yaw_bias_deg = self._smooth_value(
            prev_yaw_bias_deg,
            avoidance["yaw_bias_deg"],
            self.yaw_bias_smoothing_alpha,
        )
        vertical_bias = self._smooth_value(
            prev_vertical_bias,
            avoidance["vertical_bias"],
            self.vertical_bias_smoothing_alpha,
        )

        with state.lock:
            state.smoothed_forward_scale = forward_scale
            state.smoothed_yaw_bias_deg = yaw_bias_deg
            state.smoothed_vertical_bias = vertical_bias

        target_yaw_rate = 0.0
        if abs(dx) > self.center_deadband_px:
            target_yaw_rate = clamp(
                (dx / image_cx) * self.max_yaw_rate_deg,
                -self.max_yaw_rate_deg,
                self.max_yaw_rate_deg,
            )

        yaw_rate = clamp(
            self.target_yaw_mix * target_yaw_rate + yaw_bias_deg,
            -self.max_yaw_rate_deg,
            self.max_yaw_rate_deg,
        )
        forward_speed = self.max_forward_speed * clamp(
            self.target_forward_mix + (1.0 - self.target_forward_mix) * forward_scale,
            self.avoidance_min_forward_scale,
            1.0,
        )
        vz = clamp(
            vertical_bias,
            -self.max_vertical_speed,
            self.max_vertical_speed,
        )

        return self._make_command(
            "track_target_depth_grid",
            forward_speed,
            vz,
            yaw_rate,
            target_ratio=target_ratio,
            target_depth=target_depth,
            target_proximity=target_proximity["score"],
            target_depth_ratio=target_proximity["ratio"],
            target_center_offset_norm=target_center_offset_norm,
            center_clearance=avoidance["center_clearance"],
            left_clearance=avoidance["left_clearance"],
            right_clearance=avoidance["right_clearance"],
            upper_clearance=avoidance["upper_clearance"],
            lower_clearance=avoidance["lower_clearance"],
            horizontal_bias=avoidance["horizontal_bias"],
            vertical_bias=vertical_bias,
            raw_vertical_bias=avoidance["vertical_bias"],
            raw_forward_scale=raw_forward_scale,
            forward_scale=forward_scale,
            grid_scores=avoidance["grid_scores_text"],
        )

    def _compute_directional_avoidance(self, depth_map, bbox):
        if depth_map is None:
            return {
                "forward_scale": 0.45,
                "yaw_bias_deg": 0.0,
                "vertical_bias": 0.0,
                "center_clearance": 0.0,
                "left_clearance": 0.0,
                "right_clearance": 0.0,
                "upper_clearance": 0.0,
                "lower_clearance": 0.0,
                "horizontal_bias": 0.0,
                "grid_scores_text": "no_depth",
            }

        height, width = depth_map.shape[:2]
        band_top = int(height * self.depth_band_top_ratio)
        band_bottom = int(height * self.depth_band_bottom_ratio)
        depth_band = depth_map[band_top:band_bottom, :]
        if depth_band.size == 0:
            return {
                "forward_scale": 0.35,
                "yaw_bias_deg": 0.0,
                "vertical_bias": 0.0,
                "center_clearance": 0.0,
                "left_clearance": 0.0,
                "right_clearance": 0.0,
                "upper_clearance": 0.0,
                "lower_clearance": 0.0,
                "horizontal_bias": 0.0,
                "grid_scores_text": "empty_band",
            }

        safety_map = self._build_safety_map(depth_band)
        grid_rows = np.array_split(safety_map, 3, axis=0)
        grid_scores = []
        for row in grid_rows:
            col_scores = []
            for cell in np.array_split(row, 3, axis=1):
                col_scores.append(self._compute_cell_clearance(cell))
            grid_scores.append(col_scores)

        grid_scores = np.array(grid_scores, dtype=np.float32)
        left_clearance = float(np.mean(grid_scores[:, 0]))
        center_clearance = float(np.mean(grid_scores[:, 1]))
        right_clearance = float(np.mean(grid_scores[:, 2]))
        upper_clearance = float(np.mean(grid_scores[0, :])) + self.upward_clear_bias
        lower_clearance = float(np.mean(grid_scores[2, :])) + self.downward_clear_bias

        target_cx, _ = bbox.center()
        target_norm = clamp(target_cx / max(width - 1, 1), 0.0, 1.0)
        target_offset_norm = (target_norm - 0.5) * 2.0

        horizontal_diff = right_clearance - left_clearance
        blockage = clamp(
            (self.obstacle_block_threshold - center_clearance)
            / max(self.obstacle_block_threshold, 1e-6),
            0.0,
            1.0,
        )
        yaw_bias_deg = clamp(
            (horizontal_diff - 0.45 * target_offset_norm)
            * self.max_yaw_rate_deg
            * self.avoidance_turn_gain
            * max(blockage, 0.25),
            -self.max_yaw_rate_deg * 0.75,
            self.max_yaw_rate_deg * 0.75,
        )

        forward_scale = clamp(
            self.avoidance_min_forward_scale
            + center_clearance * (self.avoidance_clear_forward_scale - self.avoidance_min_forward_scale),
            self.avoidance_min_forward_scale,
            1.0,
        )

        vertical_bias = 0.0
        vertical_diff = upper_clearance - lower_clearance
        if blockage > self.avoidance_vertical_activation:
            vertical_bias = clamp(
                -vertical_diff
                * self.max_vertical_speed
                * self.avoidance_vertical_gain
                * blockage,
                -self.max_vertical_speed,
                self.max_vertical_speed,
            )

        return {
            "forward_scale": forward_scale,
            "yaw_bias_deg": yaw_bias_deg,
            "vertical_bias": vertical_bias,
            "center_clearance": center_clearance,
            "left_clearance": left_clearance,
            "right_clearance": right_clearance,
            "upper_clearance": upper_clearance,
            "lower_clearance": lower_clearance,
            "horizontal_bias": horizontal_diff,
            "grid_scores_text": "|".join(
                ",".join(f"{score:.2f}" for score in row) for row in grid_scores
            ),
        }

    def _build_safety_map(self, depth_band):
        values = depth_band[np.isfinite(depth_band)]
        if values.size == 0:
            return np.zeros_like(depth_band, dtype=np.float32)

        low = float(np.percentile(values, 5.0))
        high = float(np.percentile(values, 95.0))
        if abs(high - low) < 1e-6:
            normalized = np.zeros_like(depth_band, dtype=np.float32)
        else:
            normalized = np.clip((depth_band.astype(np.float32) - low) / (high - low), 0.0, 1.0)

        if self.depth_relative_mode == "larger_is_closer":
            return 1.0 - normalized
        return normalized

    def _compute_cell_clearance(self, cell):
        if cell.size == 0:
            return 0.0

        values = cell[np.isfinite(cell)]
        if values.size == 0:
            return 0.0

        far_score = float(np.percentile(values, self.depth_far_percentile))
        open_score = float(np.mean(values > self.depth_near_threshold))
        return clamp(0.65 * far_score + 0.35 * open_score, 0.0, 1.0)

    def _apply_target_proximity_slowdown(
        self,
        forward_scale,
        proximity_score,
        target_center_offset_norm,
    ):
        if proximity_score is None:
            return forward_scale

        if target_center_offset_norm > (self.target_stop_max_center_offset_ratio * 1.35):
            return forward_scale

        if proximity_score <= self.target_proximity_slowdown_threshold:
            return forward_scale

        proximity = clamp(
            (proximity_score - self.target_proximity_slowdown_threshold)
            / max(
                self.target_proximity_stop_threshold - self.target_proximity_slowdown_threshold,
                1e-6,
            ),
            0.0,
            1.0,
        )
        slowdown_scale = 1.0 - 0.85 * proximity
        return clamp(
            forward_scale * slowdown_scale,
            self.avoidance_min_forward_scale * 0.55,
            1.0,
        )

    def _estimate_target_proximity(self, depth_map, bbox, target_depth):
        if (
            depth_map is None
            or target_depth is None
            or self.depth_relative_mode != "larger_is_closer"
        ):
            return {"score": None, "ratio": None}

        height = depth_map.shape[0]
        band_top = int(height * self.depth_band_top_ratio)
        band_bottom = int(height * self.depth_band_bottom_ratio)
        active_band = depth_map[band_top:band_bottom, :]
        values = active_band[np.isfinite(active_band)]
        if values.size == 0:
            return {"score": None, "ratio": None}

        global_low = float(
            np.percentile(values, self.target_depth_global_low_percentile)
        )
        global_high = float(
            np.percentile(values, self.target_depth_global_high_percentile)
        )
        depth_score = clamp(
            (target_depth - global_low) / max(global_high - global_low, 1e-6),
            0.0,
            1.0,
        )

        global_mid = float(np.percentile(values, 50.0))
        depth_ratio = target_depth / max(global_mid, 1e-6)
        ratio_score = clamp(
            (depth_ratio - 1.0) / max(self.target_depth_ratio_cap - 1.0, 1e-6),
            0.0,
            1.0,
        )

        score = clamp(0.7 * depth_score + 0.3 * ratio_score, 0.0, 1.0)
        return {"score": score, "ratio": depth_ratio}

    def _smooth_forward_scale(self, previous, current):
        blended = self._smooth_value(previous, current, self.command_smoothing_alpha)
        delta = blended - previous
        if delta < 0.0:
            delta = max(delta, -self.forward_scale_decel_limit)
        else:
            delta = min(delta, self.forward_scale_accel_limit)
        return clamp(previous + delta, 0.0, 1.0)

    @staticmethod
    def _smooth_value(previous, current, alpha):
        alpha = clamp(alpha, 0.0, 1.0)
        return (1.0 - alpha) * previous + alpha * current

    @staticmethod
    def _weighted_percentile(values, weights, percentile):
        if values.size == 0:
            return 0.0
        sorter = np.argsort(values)
        sorted_values = values[sorter]
        sorted_weights = weights[sorter]
        cumulative = np.cumsum(sorted_weights)
        total = cumulative[-1]
        if total <= 1e-6:
            return 0.0
        threshold = (percentile / 100.0) * total
        index = int(np.searchsorted(cumulative, threshold, side="left"))
        index = max(0, min(index, sorted_values.size - 1))
        return float(sorted_values[index])

    def _sample_bbox_depth(self, depth_map, bbox):
        if depth_map is None:
            return None

        x, y, w, h = bbox.as_xywh()
        cx, cy = bbox.center()
        sample_w = max(2, int(round(w * self.target_depth_context_scale)))
        sample_h = max(2, int(round(h * self.target_depth_context_scale)))
        x0 = clamp(int(round(cx - sample_w / 2.0)), 0, depth_map.shape[1] - 1)
        x1 = clamp(int(round(cx + sample_w / 2.0)), 0, depth_map.shape[1])
        y0 = clamp(int(round(cy - sample_h / 2.0)), 0, depth_map.shape[0] - 1)
        y1 = clamp(int(round(cy + sample_h / 2.0)), 0, depth_map.shape[0])
        patch = depth_map[y0:y1, x0:x1]
        if patch.size == 0:
            return None
        values = patch[np.isfinite(patch)]
        if values.size == 0:
            return None
        return float(np.percentile(values, self.target_depth_sample_percentile))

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
