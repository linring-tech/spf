import importlib
import sys
from pathlib import Path

import numpy as np
import torch


DEPTH_ANYTHING_PATH = (
    Path(__file__).resolve().parents[1] / "third_tool" / "Depth-Anything-V2"
)
RELATIVE_MODEL_ROOT = DEPTH_ANYTHING_PATH
METRIC_MODEL_ROOT = DEPTH_ANYTHING_PATH / "metric_depth"

MODEL_CONFIGS = {
    "vits": {
        "encoder": "vits",
        "features": 64,
        "out_channels": [48, 96, 192, 384],
    },
    "vitb": {
        "encoder": "vitb",
        "features": 128,
        "out_channels": [96, 192, 384, 768],
    },
    "vitl": {
        "encoder": "vitl",
        "features": 256,
        "out_channels": [256, 512, 1024, 1024],
    },
}

METRIC_DEFAULT_MAX_DEPTH = {
    "hypersim": 20.0,
    "vkitti": 80.0,
}


def _clear_depth_anything_modules():
    for module_name in list(sys.modules):
        if module_name == "depth_anything_v2" or module_name.startswith(
            "depth_anything_v2."
        ):
            del sys.modules[module_name]


def _prepare_import_root(root: Path):
    root_str = str(root)
    for candidate in [str(METRIC_MODEL_ROOT), str(RELATIVE_MODEL_ROOT)]:
        while candidate in sys.path:
            sys.path.remove(candidate)
    sys.path.insert(0, root_str)


def _load_depth_anything_class(depth_mode: str):
    if depth_mode == "metric":
        _prepare_import_root(METRIC_MODEL_ROOT)
    else:
        _prepare_import_root(RELATIVE_MODEL_ROOT)

    _clear_depth_anything_modules()
    module = importlib.import_module("depth_anything_v2.dpt")
    return module.DepthAnythingV2


class DepthEstimator:
    def __init__(
        self,
        model_size="vits",
        device="cuda",
        depth_mode="relative",
        metric_dataset="hypersim",
        metric_max_depth=None,
    ):
        if model_size not in MODEL_CONFIGS:
            raise ValueError(
                f"Unsupported model_size '{model_size}'. Choose from: {sorted(MODEL_CONFIGS)}"
            )

        if depth_mode not in {"relative", "metric"}:
            raise ValueError(
                f"Unsupported depth_mode '{depth_mode}'. Choose from: ['relative', 'metric']"
            )

        if metric_dataset not in METRIC_DEFAULT_MAX_DEPTH:
            raise ValueError(
                f"Unsupported metric_dataset '{metric_dataset}'. Choose from: {sorted(METRIC_DEFAULT_MAX_DEPTH)}"
            )

        if device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
        else:
            self.device = device

        self.model_size = model_size
        self.depth_mode = depth_mode
        self.metric_dataset = metric_dataset
        self.metric_max_depth = (
            float(metric_max_depth)
            if metric_max_depth is not None
            else METRIC_DEFAULT_MAX_DEPTH[metric_dataset]
        )

        print(
            f"[DepthEstimator] Initializing mode={self.depth_mode}, model={self.model_size}, device={self.device}"
        )

        depth_anything_cls = _load_depth_anything_class(self.depth_mode)
        model_config = dict(MODEL_CONFIGS[model_size])
        if self.depth_mode == "metric":
            model_config["max_depth"] = self.metric_max_depth

        self.model = depth_anything_cls(**model_config)

        checkpoint_path = self._resolve_checkpoint_path()
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Depth checkpoint not found: {checkpoint_path}")

        state_dict = torch.load(checkpoint_path, map_location="cpu")
        self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device).eval()

        if self.depth_mode == "metric":
            print(
                "[DepthEstimator] Loaded checkpoint: "
                f"{checkpoint_path.name} "
                f"(dataset={self.metric_dataset}, max_depth={self.metric_max_depth}m)"
            )
        else:
            print(f"[DepthEstimator] Loaded checkpoint: {checkpoint_path.name}")

    def _resolve_checkpoint_path(self):
        if self.depth_mode == "metric":
            checkpoint_name = (
                f"depth_anything_v2_metric_{self.metric_dataset}_{self.model_size}.pth"
            )
        else:
            checkpoint_name = f"depth_anything_v2_{self.model_size}.pth"
        return DEPTH_ANYTHING_PATH / "checkpoints" / checkpoint_name

    def get_depth_map(self, image):
        """
        Return a depth map with the same spatial size as the input image.

        - relative mode: arbitrary scale
        - metric mode: meters
        """
        return self.model.infer_image(image)

    def get_depth_at_point(self, image, point_xy, percentile=50):
        """Return a robust local depth estimate around the given pixel."""
        depth_map = self.get_depth_map(image)

        x, y = int(point_xy[0]), int(point_xy[1])
        height, width = depth_map.shape[:2]

        kernel_size = 21
        y_min = max(0, y - kernel_size // 2)
        y_max = min(height, y + kernel_size // 2)
        x_min = max(0, x - kernel_size // 2)
        x_max = min(width, x + kernel_size // 2)

        local_patch = depth_map[y_min:y_max, x_min:x_max]
        return float(np.percentile(local_patch, percentile))
