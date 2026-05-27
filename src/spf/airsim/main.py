#!/usr/bin/env python3
"""
AirSim main module for SPF (See, Point, Fly)
Uses AirSim API for image capture, depth estimation, and VLM-based command processing
"""

import os
import time

import airsim
import cv2
import torch

from .controller import AirSimController
from .depth_runtime import AirSimDepthRuntime, capture_airsim_image


def check_camera_settings(client, camera_name="0"):
    """Check and display camera settings, provide guidance if resolution is too low."""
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


def main(args):
    """Main entrypoint for AirSim mode."""
    if args.test:
        print("\n=== TEST MODE WITH STATIC IMAGE ===")
        test_image_path = "frame_airsim_test.jpg"

        if not os.path.exists(test_image_path):
            print(f"Error: Test image '{test_image_path}' not found")
            return 1

        test_image = cv2.imread(test_image_path)

        config = {}
        try:
            import yaml

            with open("config_airsim.yaml", "r") as f:
                config = yaml.safe_load(f) or {}
                adaptive_mode = config.get("adaptive_mode", True)
        except Exception as e:
            print(f"Config loading failed, using default adaptive mode: {e}")
            adaptive_mode = True

        image_height, image_width = test_image.shape[:2]
        print(f"Using test image dimensions: {image_width}x{image_height}")

        client = airsim.MultirotorClient()
        client.confirmConnection()
        client.enableApiControl(True)
        client.armDisarm(True)

        controller = AirSimController(
            adaptive_mode=adaptive_mode,
            image_width=image_width,
            image_height=image_height,
            config=config,
        )

        instruction = "navigate through the crane structure safely"

        response = controller.process_spatial_command(
            test_image, instruction, depth_map=None
        )
        print(f"\nAction Response:\n{response}\n")

        controller.stop()
        return 0

    print("\n=== STARTING DRONE SPATIAL NAVIGATION (AIRSIM) ===")

    config = {}
    try:
        import yaml

        with open("config_airsim.yaml", "r") as f:
            config = yaml.safe_load(f) or {}
            adaptive_mode = config.get("adaptive_mode", True)
            camera_name = config.get("camera_name", "0")
            command_loop_delay = config.get("command_loop_delay", 0)
            depth_mode = config.get("depth_mode", "relative")
            depth_model_size = config.get("depth_model_size", "vits")
            depth_metric_dataset = config.get("depth_metric_dataset", "hypersim")
            depth_metric_max_depth = config.get("depth_metric_max_depth", 20.0)
            show_depth_window = config.get("show_depth_window", True)
            depth_loop_delay = config.get("depth_loop_delay", 0.03)
            print(f"Adaptive Mode: {adaptive_mode}")
            print(f"Camera Name: {camera_name}")
            print(f"Command loop delay: {command_loop_delay}s")
            print(f"Depth mode: {depth_mode}")
            print(f"Depth model size: {depth_model_size}")
            if depth_mode == "metric":
                print(
                    f"Depth metric dataset: {depth_metric_dataset}, max_depth={depth_metric_max_depth}m"
                )
    except Exception as e:
        print(f"Error loading config: {e}")
        print("Using default configuration")
        adaptive_mode = True
        camera_name = "0"
        command_loop_delay = 0
        depth_mode = "relative"
        depth_model_size = "vits"
        depth_metric_dataset = "hypersim"
        depth_metric_max_depth = 20.0
        show_depth_window = True
        depth_loop_delay = 0.03

    airsim_controller = None
    depth_runtime = None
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
            adaptive_mode=adaptive_mode,
            image_width=image_width,
            image_height=image_height,
            config=config,
        )

        depth_runtime = AirSimDepthRuntime(
            camera_name=camera_name,
            model_size=depth_model_size,
            device="cuda" if torch.cuda.is_available() else "cpu",
            depth_mode=depth_mode,
            metric_dataset=depth_metric_dataset,
            metric_max_depth=depth_metric_max_depth,
            show_window=show_depth_window,
            poll_interval=depth_loop_delay,
        )
        depth_runtime.start()

        if depth_runtime.wait_until_ready(timeout=10.0):
            print("[Main] Depth runtime initialized and first frame is ready.")
        else:
            print("[Main] Warning: depth runtime did not become ready within 10 seconds.")

        current_command = input(
            "\nEnter high-level command (e.g., 'navigate through the center of the crane structure'): "
        )

        print("Starting in 3 seconds...")
        time.sleep(3)

        airsim_controller.takeoff()

        print("\nStarting control loop...")
        print("Press Ctrl+C to exit")
        print("Press E to manually stop navigation and hover")

        while True:
            if airsim_controller.is_manual_stop_requested():
                mission_completed = True
                print("[Main] Manual stop requested. Exiting navigation loop.")
                break

            if args.debug:
                print("Waiting for previous actions to complete...")
                airsim_controller.wait_for_queue_empty(debug=True)
                print("Action queue empty, processing new frame...")
            else:
                airsim_controller.wait_for_queue_empty()

            if airsim_controller.is_manual_stop_requested():
                mission_completed = True
                print("[Main] Manual stop requested after controller wait. Exiting navigation loop.")
                break

            frame = None
            depth_map = None

            if depth_runtime:
                frame, depth_map, _ = depth_runtime.get_latest()

            if frame is None:
                if args.debug:
                    print(
                        "Depth runtime has no cached frame yet, falling back to direct capture."
                    )
                frame = capture_airsim_image(client, camera_name)
                depth_map = None

            if frame is None:
                print("Error: Failed to capture image from AirSim")
                time.sleep(1)
                continue

            response = airsim_controller.process_spatial_command(
                frame, current_command, depth_map=depth_map
            )
            print(f"\nAction Response:\n{response}\n")

            if airsim_controller.is_manual_stop_requested():
                mission_completed = True
                print("[Main] Manual stop requested after command processing. Exiting navigation loop.")
                break

            if airsim_controller.goal_reached:
                mission_completed = True
                print("[Main] Goal reached. Exiting navigation loop.")
                break

            time.sleep(command_loop_delay)

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback

        traceback.print_exc()
    finally:
        if depth_runtime is not None:
            depth_runtime.stop()
        if airsim_controller is not None:
            airsim_controller.stop(
                land=not mission_completed,
                skip_hover=mission_completed and airsim_controller.goal_hovered,
            )
        cv2.destroyAllWindows()

    return 0
