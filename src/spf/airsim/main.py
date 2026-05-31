#!/usr/bin/env python3
"""
AirSim main module for SPF (See, Point, Fly)

New architecture:
- Local high-frequency decision agent
- Low-frequency asynchronous monitor agent
- Depth runtime for local obstacle-aware control
"""

import time

import airsim
import cv2
import torch

from .controller import AirSimController
from .depth_runtime import AirSimDepthRuntime
from .navigation_runtime import AirSimNavigationRuntime


def check_camera_settings(client, camera_name="0"):
    try:
        camera_info = client.simGetCameraInfo(camera_name)
        print("\n=== CAMERA SETTINGS ===")
        print(f"Camera: {camera_name}")
        print(f"FOV: {camera_info.fov} degrees")
        print(f"Pose: {camera_info.pose}")

        responses = client.simGetImages(
            [airsim.ImageRequest(camera_name, airsim.ImageType.Scene, False, False)]
        )

        if responses and responses[0].width > 0:
            width = responses[0].width
            height = responses[0].height
            print(f"Resolution: {width}x{height}")

            if width < 640 or height < 480:
                print(f"\nWARNING: Camera resolution is very low ({width}x{height})")
                print(
                    "Default AirSim camera is 256x144, which is too small for good navigation."
                )
                print("\nTo fix this, configure AirSim settings.json:")
                print(
                    "  https://microsoft.github.io/AirSim/settings/#where-are-settings-stored"
                )
                print(
                    "\nA sample settings.json is provided in 'src/spf/airsim/settings.json.example'."
                )
                print(
                    "Copy settings.json.example to the appropriate location and rename it to settings.json."
                )
                print("=" * 50)
                return width, height, True

            print("Camera resolution is acceptable.")
            print("=" * 50)
            return width, height, False

        print("Could not determine camera resolution.")
        return 640, 480, True

    except Exception as e:
        print(f"Error checking camera settings: {e}")
        return 640, 480, True


def _load_config():
    import yaml

    with open("config_airsim.yaml", "r") as f:
        return yaml.safe_load(f) or {}


def main(args):
    if args.test:
        print("AirSim test mode is not yet supported in the dual-agent runtime.")
        return 1

    print("\n=== STARTING AIRSIM DUAL-AGENT NAVIGATION ===")

    try:
        config = _load_config()
    except Exception as e:
        print(f"Error loading config: {e}")
        return 1

    camera_name = config.get("camera_name", "0")
    depth_model_size = config.get("depth_model_size", "vits")
    show_depth_window = bool(config.get("show_depth_window", True))
    show_navigation_debug_window = bool(
        config.get("show_navigation_debug_window", True)
    )
    frame_loop_delay = float(config.get("frame_loop_delay", 0.03))
    depth_loop_delay = float(config.get("depth_loop_delay", 0.10))
    decision_period = float(config.get("decision_period", 1.0 / 30.0))
    monitor_period_sec = float(config.get("monitor_period_sec", 2.0))
    depth_mode = "relative"

    print(f"Camera Name: {camera_name}")
    print(f"Depth Mode: {depth_mode}")
    print(f"Depth Model Size: {depth_model_size}")
    print(f"Decision Agent Period: {decision_period:.3f}s")
    print(f"Monitor Agent Period: {monitor_period_sec:.2f}s")
    print(f"Navigation Debug Window: {show_navigation_debug_window}")

    airsim_controller = None
    depth_runtime = None
    navigation_runtime = None
    mission_completed = False

    try:
        client = airsim.MultirotorClient()
        client.confirmConnection()
        print("Connected to AirSim")

        image_width, image_height, needs_config = check_camera_settings(
            client, camera_name
        )

        if needs_config:
            response = input("\nCamera resolution is low. Continue anyway? (y/n): ")
            if response.lower() != "y":
                print("Please update settings.json and restart AirSim, then try again.")
                return 1

        airsim_controller = AirSimController(
            image_width=image_width,
            image_height=image_height,
            config=config,
        )

        depth_runtime = AirSimDepthRuntime(
            camera_name=camera_name,
            model_size=depth_model_size,
            device="cuda" if torch.cuda.is_available() else "cpu",
            depth_mode=depth_mode,
            show_window=show_depth_window,
            frame_poll_interval=frame_loop_delay,
            depth_poll_interval=depth_loop_delay,
        )
        depth_runtime.start()

        if not depth_runtime.wait_until_ready(timeout=10.0):
            print("[Main] Warning: depth runtime did not become ready within 10 seconds.")
        else:
            print("[Main] Depth runtime initialized and first frame is ready.")

        current_command = input("\nEnter navigation command: ").strip()
        if not current_command:
            print("Empty command, exiting.")
            return 1

        print("Starting in 3 seconds...")
        time.sleep(3)

        airsim_controller.takeoff()

        navigation_runtime = AirSimNavigationRuntime(
            controller=airsim_controller,
            depth_runtime=depth_runtime,
            config=config,
            image_width=image_width,
            image_height=image_height,
        )
        navigation_runtime.show_debug_window = show_navigation_debug_window
        navigation_runtime.initialize_target(current_command)
        navigation_runtime.start()

        print("\nStarting dual-agent runtime...")
        print("Press Ctrl+C to exit")
        print("Press · to manually stop navigation and hover")

        while True:
            if airsim_controller.is_manual_stop_requested():
                navigation_runtime.notify_manual_stop()
                mission_completed = True
                print("[Main] Manual stop requested. Exiting runtime.")
                break

            if navigation_runtime.should_stop():
                mission_completed = True
                snapshot = navigation_runtime.get_status_snapshot()
                print(
                    "[Main] Navigation stop condition reached: "
                    f"{snapshot['monitor_status']} / {snapshot['monitor_reason']}"
                )
                break

            if args.debug:
                snapshot = navigation_runtime.get_status_snapshot()
                print(
                    "[Main] tracker="
                    f"{snapshot['tracker_status']} ({snapshot['tracker_confidence']:.2f}), "
                    f"monitor={snapshot['monitor_status']}, "
                    f"decision={snapshot['decision_debug']}, "
                    f"target_ratio={snapshot['target_visible_ratio']:.3f}, "
                    f"target_depth={snapshot['target_depth_value']}"
                )

            time.sleep(0.2)

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback

        traceback.print_exc()
    finally:
        if navigation_runtime is not None:
            navigation_runtime.stop()
        if depth_runtime is not None:
            depth_runtime.stop()
        if airsim_controller is not None:
            airsim_controller.stop(
                land=not mission_completed,
                skip_hover=mission_completed and airsim_controller.goal_hovered,
                keep_hover=mission_completed,
            )
        cv2.destroyAllWindows()

    return 0
