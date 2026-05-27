import json
import time
from typing import List

import cv2
import numpy as np

from ..base.action_projector import ActionProjector
from ..base.drone_space import ActionPoint
from .drone_space import AirSimDroneActionSpace


class AirSimActionProjector(ActionProjector):
    def __init__(
        self,
        image_width=1920,
        image_height=1080,
        adaptive_mode=True,
        config_path="config_airsim.yaml",
        config=None,
    ):
        super().__init__(image_width, image_height, config_path)

        self.adaptive_mode = adaptive_mode
        self.config = config or {}
        self.action_space = AirSimDroneActionSpace(n_samples=8)

        self.depth_patch_size = max(3, int(self.config.get("depth_patch_size", 21)))
        if self.depth_patch_size % 2 == 0:
            self.depth_patch_size += 1

        self.depth_mode = self.config.get("depth_mode", "relative")
        self.depth_relative_mode = self.config.get(
            "depth_relative_mode", "larger_is_closer"
        )
        self.depth_percentile_low = float(self.config.get("depth_percentile_low", 5))
        self.depth_percentile_high = float(self.config.get("depth_percentile_high", 95))
        self.depth_min_projection = float(
            self.config.get("depth_min_projection", 0.5)
        )
        self.depth_max_projection = float(
            self.config.get("depth_max_projection", 3.0)
        )
        self.depth_projection_scale = float(
            self.config.get("depth_projection_scale", 1.0)
        )
        self.depth_projection_bias = float(
            self.config.get("depth_projection_bias", 0.0)
        )
        self.depth_stop_distance = float(
            self.config.get("depth_stop_distance", 0.7)
        )
        self.depth_metric_clip = bool(self.config.get("depth_metric_clip", True))
        self.relative_depth_odom_correction_enabled = bool(
            self.config.get("relative_depth_odom_correction_enabled", False)
        )
        self.relative_depth_odom_scale = float(
            self.config.get("relative_depth_odom_scale_init", 1.0)
        )
        self.relative_depth_odom_correction_alpha = float(
            self.config.get("relative_depth_odom_correction_alpha", 0.25)
        )
        self.relative_depth_odom_min_scale = float(
            self.config.get("relative_depth_odom_min_scale", 0.4)
        )
        self.relative_depth_odom_max_scale = float(
            self.config.get("relative_depth_odom_max_scale", 2.5)
        )
        self.relative_depth_odom_min_update_distance = float(
            self.config.get("relative_depth_odom_min_update_distance", 0.75)
        )

        print(
            f"[AirSimActionProjector] Initialized with {self.api_provider} provider using model: {self.model_name} and depth_mode={self.depth_mode}"
        )
        if self.is_relative_odom_correction_active():
            print(
                "[AirSimActionProjector] Relative depth odom correction enabled: "
                f"scale={self.relative_depth_odom_scale:.2f}, "
                f"alpha={self.relative_depth_odom_correction_alpha:.2f}"
            )

    def _determine_model_name(self):
        if self.custom_model:
            return self.custom_model

        if self.api_provider == "openai":
            return "google/gemini-2.5-flash"
        return "gemini-2.5-flash"

    def get_vlm_points(
        self, image: np.ndarray, instruction: str, depth_map=None, **kwargs
    ) -> List[ActionPoint]:
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        try:
            actions = [self._get_single_action(image, instruction, depth_map=depth_map)]

            if actions and actions[0] is not None:
                viz_image = image.copy()

                for i, action in enumerate(actions, 1):
                    cv2.circle(
                        viz_image,
                        (int(action.screen_x), int(action.screen_y)),
                        10,
                        (0, 255, 0),
                        -1,
                    )

                    cv2.putText(
                        viz_image,
                        f"{i}: ({action.dx:.1f}, {action.dy:.1f}, {action.dz:.1f})",
                        (int(action.screen_x) + 15, int(action.screen_y)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                    )

                    if hasattr(action, "projection_depth"):
                        depth_unit = getattr(action, "depth_unit", "")
                        cv2.putText(
                            viz_image,
                            f"depth={action.projection_depth:.2f}{depth_unit}",
                            (int(action.screen_x) + 15, int(action.screen_y) + 28),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 255, 255),
                            2,
                        )

                save_path = f"{self.output_dir}/decision_{timestamp}.jpg"
                cv2.imwrite(save_path, viz_image)

                decision_data = {
                    "timestamp": timestamp,
                    "mode": "airsim",
                    "adaptive_mode": self.adaptive_mode,
                    "instruction": instruction,
                    "actions": [],
                }

                for action in actions:
                    action_data = {
                        "dx": action.dx,
                        "dy": action.dy,
                        "dz": action.dz,
                        "screen_x": action.screen_x,
                        "screen_y": action.screen_y,
                    }

                    for field in [
                        "projection_depth",
                        "relative_depth_value",
                        "distance_ratio",
                        "adaptive_depth",
                        "velocity_multiplier",
                        "odom_correction_scale",
                    ]:
                        if hasattr(action, field):
                            action_data[field] = getattr(action, field)

                    decision_data["actions"].append(action_data)

                with open(f"{self.output_dir}/decision_{timestamp}.json", "w") as f:
                    json.dump(decision_data, f, indent=2)

            return actions

        except Exception as e:
            print(f"Error getting points: {e}")
            return []

    def _get_single_action(
        self, image: np.ndarray, instruction: str, depth_map=None, **kwargs
    ) -> ActionPoint:
        prompt = f"""You are a drone navigation expert analyzing a drone camera view.

Task: {instruction}

First, identify ALL objects in the image that match the description "{instruction}".
Then, select the MOST RELEVANT target object and place a single point DIRECTLY ON that object.

Return in this exact JSON format:
[{{"point": [y, x], "label": "action description"}}]

Coordinate system:
- x: 0-1000 scale (500=center, >500=right, <500=left)
- y: 0-1000 scale (lower values=higher in image/sky)

IMPORTANT:
- Place the point PRECISELY on the center of the target object
- Choose the largest/closest matching object if multiple exist
- Do NOT estimate depth
- Your accuracy in point placement is critical for navigation success"""

        try:
            response_text = self.vlm_client.generate_response(prompt, image)

            from ..clients.vlm_client import VLMClient

            response_text = VLMClient.clean_response_text(response_text)

            print(f"\n{self.api_provider.upper()} Response:")
            print(response_text)

            points_data = json.loads(response_text)
            if not points_data:
                raise ValueError("No points returned from VLM")

            point_info = points_data[0]

            y, x = point_info["point"]
            pixel_x = int((x / 1000.0) * self.image_width)
            pixel_y = int((y / 1000.0) * self.image_height)
            pixel_x = max(0, min(pixel_x, self.image_width - 1))
            pixel_y = max(0, min(pixel_y, self.image_height - 1))

            projection_depth, depth_info = self._estimate_projection_depth(
                depth_map, pixel_x, pixel_y
            )

            x3d, y3d, z3d = self.reverse_project_point(
                (pixel_x, pixel_y), depth=projection_depth
            )

            action = ActionPoint(
                dx=x3d,
                dy=y3d,
                dz=z3d,
                action_type="move",
                screen_x=pixel_x,
                screen_y=pixel_y,
            )

            action.projection_depth = projection_depth
            action.relative_depth_value = depth_info["relative_depth_value"]
            action.distance_ratio = depth_info["distance_ratio"]
            action.depth_mode = self.depth_mode
            action.depth_unit = self._get_depth_unit_label()
            action.velocity_multiplier = self._calculate_velocity_multiplier(
                projection_depth, depth_info["distance_ratio"]
            )
            action.adaptive_depth = action.velocity_multiplier
            action.odom_correction_scale = self.relative_depth_odom_scale

            print(f"\nIdentified single action: {point_info['label']}")
            print(f"2D Normalized: ({x}, {y})")
            print(f"2D Pixels: ({pixel_x}, {pixel_y})")
            print(
                "[Depth] "
                f"{'metric' if self.depth_mode == 'metric' else 'relative'}={depth_info['relative_depth_value']:.4f}, "
                f"ratio={depth_info['distance_ratio']:.3f}, "
                f"projected={projection_depth:.2f}{action.depth_unit}, "
                f"scale={self.depth_projection_scale:.2f}, bias={self.depth_projection_bias:.2f}"
            )
            if self.is_relative_odom_correction_active():
                print(
                    f"[Depth Odom] learned_scale={self.relative_depth_odom_scale:.3f}"
                )
            if action.velocity_multiplier is not None:
                print(f"Velocity Multiplier: {action.velocity_multiplier:.2f}")
            else:
                print("Velocity Multiplier: fixed (adaptive_mode disabled)")
            print(f"3D Vector: ({x3d:.2f}, {y3d:.2f}, {z3d:.2f})")

            return action

        except Exception as e:
            print(f"Error in single action mode: {e}")
            print("Full response:")
            if "response_text" in locals():
                print(response_text)
            return None

    def _estimate_projection_depth(self, depth_map, pixel_x, pixel_y):
        fallback_depth = (self.depth_min_projection + self.depth_max_projection) / 2.0
        fallback_info = {
            "relative_depth_value": fallback_depth,
            "distance_ratio": 0.5,
        }

        if depth_map is None:
            print("[Depth] No depth map available; using fallback projection depth.")
            return fallback_depth, fallback_info

        try:
            height, width = depth_map.shape[:2]
            half_patch = self.depth_patch_size // 2

            x_min = max(0, pixel_x - half_patch)
            x_max = min(width, pixel_x + half_patch + 1)
            y_min = max(0, pixel_y - half_patch)
            y_max = min(height, pixel_y + half_patch + 1)

            local_patch = depth_map[y_min:y_max, x_min:x_max]
            if local_patch.size == 0:
                print("[Depth] Empty local patch; using fallback projection depth.")
                return fallback_depth, fallback_info

            local_depth = float(self._sample_local_depth(local_patch))

            if self.depth_mode == "metric":
                projection_depth = self._apply_projection_adjustment(local_depth)
                if self.depth_metric_clip:
                    projection_depth = float(
                        np.clip(
                            projection_depth,
                            self.depth_min_projection,
                            self.depth_max_projection,
                        )
                    )

                if abs(self.depth_max_projection - self.depth_min_projection) < 1e-6:
                    distance_ratio = 0.5
                else:
                    distance_ratio = float(
                        np.clip(
                            (projection_depth - self.depth_min_projection)
                            / (self.depth_max_projection - self.depth_min_projection),
                            0.0,
                            1.0,
                        )
                    )

                depth_info = {
                    "relative_depth_value": local_depth,
                    "distance_ratio": distance_ratio,
                }
                return projection_depth, depth_info

            global_low = float(np.percentile(depth_map, self.depth_percentile_low))
            global_high = float(np.percentile(depth_map, self.depth_percentile_high))

            if abs(global_high - global_low) < 1e-6:
                print("[Depth] Global depth range collapsed; using fallback projection depth.")
                return fallback_depth, fallback_info

            normalized_depth = np.clip(
                (local_depth - global_low) / (global_high - global_low), 0.0, 1.0
            )

            if self.depth_relative_mode == "larger_is_farther":
                distance_ratio = float(normalized_depth)
            else:
                distance_ratio = float(1.0 - normalized_depth)

            projection_depth = self.depth_min_projection + distance_ratio * (
                self.depth_max_projection - self.depth_min_projection
            )
            projection_depth = self._apply_projection_adjustment(projection_depth)
            projection_depth = self._apply_relative_odom_correction(projection_depth)

            depth_info = {
                "relative_depth_value": local_depth,
                "distance_ratio": distance_ratio,
            }
            return projection_depth, depth_info

        except Exception as e:
            print(f"[Depth] Failed to estimate projection depth: {e}")
            return fallback_depth, fallback_info

    def _sample_local_depth(self, local_patch):
        if self.depth_mode == "metric":
            return np.percentile(local_patch, 50)

        if self.depth_relative_mode == "larger_is_farther":
            return np.percentile(local_patch, 40)
        return np.percentile(local_patch, 60)

    def _apply_projection_adjustment(self, projection_depth):
        adjusted_depth = (
            projection_depth * self.depth_projection_scale
            + self.depth_projection_bias
        )
        return max(0.0, float(adjusted_depth))

    def _apply_relative_odom_correction(self, projection_depth):
        if not self.is_relative_odom_correction_active():
            return projection_depth

        corrected_depth = projection_depth * self.relative_depth_odom_scale
        corrected_depth = float(
            np.clip(
                corrected_depth,
                self.depth_min_projection,
                self.depth_max_projection,
            )
        )
        return corrected_depth

    def is_relative_odom_correction_active(self):
        return (
            self.depth_mode == "relative"
            and self.relative_depth_odom_correction_enabled
        )

    def update_relative_depth_from_odom(self, actual_distance, estimated_distance):
        if not self.is_relative_odom_correction_active():
            return

        if estimated_distance < self.relative_depth_odom_min_update_distance:
            print(
                "[Depth Odom] Skipping correction update for short move: "
                f"estimated={estimated_distance:.2f}m"
            )
            return

        ratio = float(actual_distance / max(estimated_distance, 1e-6))
        target_scale = np.clip(
            self.relative_depth_odom_scale * ratio,
            self.relative_depth_odom_min_scale,
            self.relative_depth_odom_max_scale,
        )
        alpha = float(np.clip(self.relative_depth_odom_correction_alpha, 0.0, 1.0))
        new_scale = (1.0 - alpha) * self.relative_depth_odom_scale + alpha * float(
            target_scale
        )
        new_scale = float(
            np.clip(
                new_scale,
                self.relative_depth_odom_min_scale,
                self.relative_depth_odom_max_scale,
            )
        )

        print(
            "[Depth Odom] actual="
            f"{actual_distance:.2f}m, estimated={estimated_distance:.2f}m, "
            f"ratio={ratio:.3f}, scale {self.relative_depth_odom_scale:.3f}->{new_scale:.3f}"
        )
        self.relative_depth_odom_scale = new_scale

    def _get_depth_unit_label(self):
        if self.depth_mode == "metric":
            return "m"
        if self.is_relative_odom_correction_active():
            return "m_est"
        return "rel"

    def _calculate_velocity_multiplier(self, projection_depth, distance_ratio):
        if not self.adaptive_mode:
            return None

        if projection_depth <= self.depth_stop_distance:
            print(
                f"[Depth] Projection depth {projection_depth:.2f}m is below stop distance; holding position."
            )
            return 0.0

        multiplier = 0.35 + distance_ratio * 1.65
        multiplier = float(np.clip(multiplier, 0.2, 2.0))

        print(
            f"AirSim adaptive depth ratio {distance_ratio:.2f} -> velocity multiplier {multiplier:.2f}"
        )

        return multiplier
