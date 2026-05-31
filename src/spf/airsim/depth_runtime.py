import threading
import time

import airsim
import cv2
import numpy as np

from depth.depth_estimator import DepthEstimator


DEPTH_WINDOW_NAME = "AirSim Depth"


def capture_airsim_image(client, camera_name="0"):
    """Capture a scene image from AirSim and return it as a numpy array."""
    try:
        responses = client.simGetImages(
            [airsim.ImageRequest(camera_name, airsim.ImageType.Scene, False, False)]
        )

        if not responses:
            print("Error: No image response from AirSim")
            return None

        response = responses[0]
        if response.height == 0 or response.width == 0:
            print(f"Error: Invalid image dimensions {response.width}x{response.height}")
            return None

        img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
        return img1d.reshape(response.height, response.width, 3)

    except Exception as e:
        print(f"Error capturing AirSim image: {e}")
        return None


class AirSimDepthRuntime:
    """
    Background RGB/depth provider for AirSim.

    It continuously captures frames, computes depth maps, caches the latest result,
    and optionally shows a live depth window for debugging.
    """

    def __init__(
        self,
        camera_name="0",
        model_size="vits",
        device="cpu",
        depth_mode="relative",
        metric_dataset="hypersim",
        metric_max_depth=None,
        show_window=True,
        frame_poll_interval=0.03,
        depth_poll_interval=0.10,
    ):
        self.camera_name = camera_name
        self.show_window = show_window
        self.frame_poll_interval = max(float(frame_poll_interval), 0.01)
        self.depth_poll_interval = max(float(depth_poll_interval), 0.02)
        self.depth_mode = depth_mode

        self.frame_client = airsim.MultirotorClient()
        self.frame_client.confirmConnection()
        self.depth_client = airsim.MultirotorClient()
        self.depth_client.confirmConnection()
        self.depth_estimator = DepthEstimator(
            model_size=model_size,
            device=device,
            depth_mode=depth_mode,
            metric_dataset=metric_dataset,
            metric_max_depth=metric_max_depth,
        )

        self._stop_event = threading.Event()
        self._frame_thread = None
        self._depth_thread = None
        self._data_lock = threading.Lock()
        self._latest_frame = None
        self._latest_depth = None
        self._latest_frame_timestamp = 0.0
        self._latest_depth_timestamp = 0.0
        self._window_initialized = False

    def start(self):
        if self._frame_thread and self._frame_thread.is_alive():
            return

        self._stop_event.clear()
        self._frame_thread = threading.Thread(
            target=self._frame_loop,
            name="airsim-frame-runtime",
            daemon=True,
        )
        self._depth_thread = threading.Thread(
            target=self._depth_loop,
            name="airsim-depth-runtime",
            daemon=True,
        )
        self._frame_thread.start()
        self._depth_thread.start()

    def stop(self):
        self._stop_event.set()

        if self._frame_thread and self._frame_thread.is_alive():
            self._frame_thread.join(timeout=2.0)
        if self._depth_thread and self._depth_thread.is_alive():
            self._depth_thread.join(timeout=2.0)

        self._destroy_window()

    def wait_until_ready(self, timeout=10.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            frame, depth_map, _ = self.get_latest()
            if frame is not None and depth_map is not None:
                return True
            time.sleep(0.05)
        return False

    def get_latest(self):
        with self._data_lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            depth_map = None if self._latest_depth is None else self._latest_depth.copy()
            frame_timestamp = self._latest_frame_timestamp
            depth_timestamp = self._latest_depth_timestamp
        return frame, depth_map, max(frame_timestamp, depth_timestamp)

    def get_timestamps(self):
        with self._data_lock:
            return self._latest_frame_timestamp, self._latest_depth_timestamp

    def get_latest_frame(self):
        frame, _, _ = self.get_latest()
        return frame

    def get_latest_frame_packet(self):
        with self._data_lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            frame_timestamp = self._latest_frame_timestamp
        return frame, frame_timestamp

    def get_latest_depth(self):
        _, depth_map, _ = self.get_latest()
        return depth_map

    def get_depth_at_pixel(self, x, y):
        depth_map = self.get_latest_depth()
        if depth_map is None:
            return None

        height, width = depth_map.shape[:2]
        x = max(0, min(int(x), width - 1))
        y = max(0, min(int(y), height - 1))
        return float(depth_map[y, x])

    def _frame_loop(self):
        while not self._stop_event.is_set():
            try:
                frame = capture_airsim_image(self.frame_client, self.camera_name)
                if frame is None:
                    time.sleep(self.frame_poll_interval)
                    continue
                timestamp = time.time()

                with self._data_lock:
                    self._latest_frame = frame.copy()
                    self._latest_frame_timestamp = timestamp

            except Exception as e:
                print(f"[AirSimDepthRuntime] Background frame update failed: {e}")
                time.sleep(0.1)

            time.sleep(self.frame_poll_interval)

    def _depth_loop(self):
        while not self._stop_event.is_set():
            try:
                with self._data_lock:
                    frame = None if self._latest_frame is None else self._latest_frame.copy()

                if frame is None:
                    time.sleep(self.depth_poll_interval)
                    continue

                depth_map = self.depth_estimator.get_depth_map(frame)
                timestamp = time.time()

                with self._data_lock:
                    self._latest_depth = depth_map.copy()
                    self._latest_depth_timestamp = timestamp

                if self.show_window and not self._render_depth(depth_map):
                    print(
                        "[AirSimDepthRuntime] Depth window closed; visualization disabled."
                    )
                    self.show_window = False

            except Exception as e:
                print(f"[AirSimDepthRuntime] Background depth update failed: {e}")
                time.sleep(0.1)

            time.sleep(self.depth_poll_interval)

        self._destroy_window()
        print("[AirSimDepthRuntime] Stopped.")

    def _render_depth(self, depth_map):
        try:
            if not self._window_initialized:
                cv2.namedWindow(DEPTH_WINDOW_NAME, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(DEPTH_WINDOW_NAME, 640, 480)
                self._window_initialized = True

            depth_display = cv2.normalize(
                depth_map, None, 0, 255, cv2.NORM_MINMAX
            ).astype(np.uint8)
            depth_colored = cv2.applyColorMap(depth_display, cv2.COLORMAP_INFERNO)

            height, width = depth_map.shape[:2]
            center_x = width // 2
            center_y = height // 2
            center_depth = float(depth_map[center_y, center_x])
            depth_unit = "m" if self.depth_mode == "metric" else "rel"

            cv2.circle(depth_colored, (center_x, center_y), 5, (255, 255, 255), -1)
            cv2.putText(
                depth_colored,
                f"Center depth: {center_depth:.3f} {depth_unit}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow(DEPTH_WINDOW_NAME, depth_colored)
            cv2.waitKey(1)

            return cv2.getWindowProperty(DEPTH_WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 1

        except cv2.error as e:
            print(f"[AirSimDepthRuntime] Depth visualization failed: {e}")
            self._destroy_window()
            return False

    def _destroy_window(self):
        if not self._window_initialized:
            return

        try:
            if cv2.getWindowProperty(DEPTH_WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 0:
                cv2.destroyWindow(DEPTH_WINDOW_NAME)
        except cv2.error:
            pass
        finally:
            self._window_initialized = False
