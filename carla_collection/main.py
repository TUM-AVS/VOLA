#!/usr/bin/env python
"""
CARLA Lane Detection Demo
Detects and visualizes road lanes from camera view.
"""

import os
import sys
import random
import argparse
import numpy as np
import cv2
import math

try:
    import carla
except ImportError:
    print("Failed to load CARLA. Use Python 3.7 and put the CARLA 0.9.15 egg on PYTHONPATH (see README.md).")
    sys.exit(1)

# Import our modules
from camera_processor import (
    CameraSync,
    process_rgb_image,
    process_depth_image,
    process_instance_image,
    process_semantic_image,
    get_road_mask,
)
from lane_utils import detect_road_lanes, paint_lanes_on_image, paint_parallel_lanes_on_image
from helpers.traffic import generate_traffic, cleanup_traffic
import matplotlib.pyplot as plt

# ===== CONFIGURATION =====
# Data collection settings
MAX_FRAMES = 1200
COLLECTION_INTERVAL = 2.0  # Seconds between frame captures
FIXED_DELTA_SECONDS = 0.05  # Simulation timestep (20 FPS)
DEFAULT_TOWN = 'Town05'

# Camera settings
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720
CAMERA_FOV = 90.0

# Traffic settings
NUM_VEHICLES = 100
NUM_WALKERS = 100

# Lane detection settings
LANE_SEARCH_DISTANCE = 300.0
LANE_ALPHA = 0.5

# Frame filtering settings
MIN_MOVEMENT_DISTANCE = 0.1  # Meters; skip frame if ego moved less than this from last saved frame

# Lane width by map (meters)
LANE_WIDTH_CONFIG = {
    'Town01': 4.0,
    'Town02': 4.0,
    'Town03': 3.5,
    'Town04': 3.5,
    'Town05': 3.5,
    'Town10HD': 3.5,
}


def _get_reachability_colors():
    """Generate color gradient for lane reachability visualization.
    
    Returns A (current), A1 (changeable), A2 (unreachable), A3 (all visible)
    where colors smoothly transition from most to least reachable.
    """
    cmap = plt.get_cmap('RdYlGn_r')
    
    # Get first two colors from the 7-color palette
    A_rgba = cmap(0.0 / 6.0)  # Position 0
    B_rgba = cmap(1.0 / 6.0)  # Position 1
    
    # Convert to BGR
    A = (int(A_rgba[2] * 255), int(A_rgba[1] * 255), int(A_rgba[0] * 255))
    B = (int(B_rgba[2] * 255), int(B_rgba[1] * 255), int(B_rgba[0] * 255))
    
    # Generate 3 intermediate colors between A and B
    A1_rgba = tuple(A_rgba[i] * 0.75 + B_rgba[i] * 0.25 for i in range(3))
    A2_rgba = tuple(A_rgba[i] * 0.50 + B_rgba[i] * 0.50 for i in range(3))
    A3_rgba = tuple(A_rgba[i] * 0.25 + B_rgba[i] * 0.75 for i in range(3))
    
    A1 = (int(A1_rgba[2] * 255), int(A1_rgba[1] * 255), int(A1_rgba[0] * 255))
    A2 = (int(A2_rgba[2] * 255), int(A2_rgba[1] * 255), int(A2_rgba[0] * 255))
    A3 = (int(A3_rgba[2] * 255), int(A3_rgba[1] * 255), int(A3_rgba[0] * 255))
    
    return A, A1, A2, A3


def replace_lane_colors(image):
    """Replace clear lane colors with gradient colors.
    
    Replaces:
    - Green (0, 255, 0) -> A (current)
    - Yellow (0, 255, 255) -> A1 (changeable)
    - Orange (0, 165, 255) -> A2 (unreachable)
    - Red (0, 0, 255) -> A3 (all visible)
    """
    color_A, color_A1, color_A2, color_A3 = _get_reachability_colors()
    
    # Create output image
    result = image.copy()
    
    # Define source colors (BGR)
    color_green = np.array([0, 255, 0], dtype=np.uint8)
    color_yellow = np.array([0, 255, 255], dtype=np.uint8)
    color_orange = np.array([0, 165, 255], dtype=np.uint8)
    color_red = np.array([0, 0, 255], dtype=np.uint8)
    
    # Replace colors (process in reverse order to preserve layer priority)
    # Layer 4 (highest priority) -> Layer 1 (lowest priority)
    mask_red = np.all(image == color_red, axis=-1)
    result[mask_red] = color_A3
    
    mask_orange = np.all(image == color_orange, axis=-1)
    result[mask_orange] = color_A2
    
    mask_yellow = np.all(image == color_yellow, axis=-1)
    result[mask_yellow] = color_A1
    
    mask_green = np.all(image == color_green, axis=-1)
    result[mask_green] = color_A
    
    return result


def get_lane_width(world):
    """Get lane width for the current map."""
    map_name = world.get_map().name.split('/')[-1]  # Extract map name from path
    if map_name not in LANE_WIDTH_CONFIG:
        raise ValueError(f"Unsupported map: {map_name}. Supported maps: {list(LANE_WIDTH_CONFIG.keys())}")
    lane_width = LANE_WIDTH_CONFIG[map_name]
    print(f"Lane width for {map_name} is {lane_width}m")
    return lane_width


def setup_cameras(world, vehicle, image_width=1280, image_height=720, fov=90.0):
    """Setup RGB, depth, semantic, and instance cameras on vehicle."""
    blueprint_library = world.get_blueprint_library()
    camera_sync = CameraSync()
    cameras = []
    
    # Camera position
    camera_transform = carla.Transform(
        carla.Location(x=2.5, z=1.5),
        carla.Rotation(pitch=-10)
    )
    
    # RGB Camera
    rgb_bp = blueprint_library.find('sensor.camera.rgb')
    rgb_bp.set_attribute('image_size_x', str(image_width))
    rgb_bp.set_attribute('image_size_y', str(image_height))
    rgb_bp.set_attribute('fov', str(fov))
    rgb_camera = world.spawn_actor(rgb_bp, camera_transform, attach_to=vehicle, attachment_type=carla.AttachmentType.Rigid)
    rgb_camera.listen(camera_sync.rgb_callback)
    cameras.append(rgb_camera)
    
    # Depth Camera
    depth_bp = blueprint_library.find('sensor.camera.depth')
    depth_bp.set_attribute('image_size_x', str(image_width))
    depth_bp.set_attribute('image_size_y', str(image_height))
    depth_bp.set_attribute('fov', str(fov))
    depth_camera = world.spawn_actor(depth_bp, camera_transform, attach_to=vehicle, attachment_type=carla.AttachmentType.Rigid)
    depth_camera.listen(camera_sync.depth_callback)
    cameras.append(depth_camera)

    # Semantic Segmentation Camera
    semantic_bp = blueprint_library.find('sensor.camera.semantic_segmentation')
    semantic_bp.set_attribute('image_size_x', str(image_width))
    semantic_bp.set_attribute('image_size_y', str(image_height))
    semantic_bp.set_attribute('fov', str(fov))
    semantic_camera = world.spawn_actor(semantic_bp, camera_transform, attach_to=vehicle, attachment_type=carla.AttachmentType.Rigid)
    semantic_camera.listen(camera_sync.semantic_callback)
    cameras.append(semantic_camera)

    # Instance Segmentation Camera
    instance_bp = blueprint_library.find('sensor.camera.instance_segmentation')
    instance_bp.set_attribute('image_size_x', str(image_width))
    instance_bp.set_attribute('image_size_y', str(image_height))
    instance_bp.set_attribute('fov', str(fov))
    instance_camera = world.spawn_actor(instance_bp, camera_transform, attach_to=vehicle, attachment_type=carla.AttachmentType.Rigid)
    instance_camera.listen(camera_sync.instance_callback)
    cameras.append(instance_camera)
    
    return cameras, camera_sync, rgb_camera


def collect_frame_metadata(vehicle, world, map_name, frame_count):
    """Collect metadata for current frame.
    
    Returns:
        Dictionary with frame metadata including vehicle state and weather
    """
    frame_id = f"{map_name}_{frame_count:04d}"
    location = vehicle.get_location()
    rotation = vehicle.get_transform().rotation
    velocity = vehicle.get_velocity()
    speed = math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
    weather = world.get_weather()
    
    return {
        "id": frame_id,
        "map": map_name,
        "frame": f"{frame_count:04d}",
        "velocity": float(speed),
        "vehicle": {
            "location": {"x": float(location.x), "y": float(location.y), "z": float(location.z)},
            "rotation": {"pitch": float(rotation.pitch), "yaw": float(rotation.yaw), "roll": float(rotation.roll)}
        },
        "weather": {
            "cloudiness": float(weather.cloudiness),
            "precipitation": float(weather.precipitation),
            "precipitation_deposits": float(weather.precipitation_deposits),
            "wind_intensity": float(weather.wind_intensity),
            "sun_azimuth_angle": float(weather.sun_azimuth_angle),
            "sun_altitude_angle": float(weather.sun_altitude_angle),
            "fog_density": float(weather.fog_density),
            "fog_distance": float(weather.fog_distance),
            "wetness": float(weather.wetness)
        }
    }


def process_single_frame(camera_sync, vehicle, world, world_map, rgb_camera, lane_width):
    """Process camera data for a single frame and generate all visualizations.
    
    Returns:
        Dictionary containing all processed images and detection results
    """
    # Process camera images
    rgb_array = process_rgb_image(camera_sync.rgb_image)
    instance_raw = process_instance_image(camera_sync.instance_image)
    semantic_tags, semantic_colored, drivability_image = process_semantic_image(camera_sync.semantic_image)
    depth_array = process_depth_image(camera_sync.depth_image)
    road_mask = get_road_mask(semantic_tags)
    
    # Detect lane segments
    camera_transform = rgb_camera.get_transform()
    _, road_lane_segments = detect_road_lanes(
        road_mask, depth_array, camera_transform, world_map,
        IMAGE_WIDTH, IMAGE_HEIGHT, CAMERA_FOV, vehicle, downsample=2
    )
    
    # Generate parallel lanes visualization for UI overlay
    parallel_lanes_image = paint_parallel_lanes_on_image(
        rgb_array, vehicle, world_map, camera_transform,
        IMAGE_WIDTH, IMAGE_HEIGHT, CAMERA_FOV, road_mask,
        road_lane_segments, search_distance=LANE_SEARCH_DISTANCE, 
        lane_width=lane_width, alpha=LANE_ALPHA
    )

    # Generate a clear-color lanes overlay for drivability blending
    parallel_lanes_overlay = paint_parallel_lanes_on_image(
        rgb_array, vehicle, world_map, camera_transform,
        IMAGE_WIDTH, IMAGE_HEIGHT, CAMERA_FOV, road_mask,
        road_lane_segments, search_distance=LANE_SEARCH_DISTANCE, 
        lane_width=lane_width, alpha=1.0
    )
    
    # Overlay lanes on drivability image where road exists
    # Replace clear colors with gradient colors for drivability overlay
    parallel_lanes_gradient = replace_lane_colors(parallel_lanes_overlay)
    mask_3ch = cv2.cvtColor(road_mask, cv2.COLOR_GRAY2BGR)
    drivability_with_lanes = np.where(mask_3ch == 255, parallel_lanes_gradient, drivability_image)
    
    return {
        'rgb': rgb_array,
        'depth': depth_array,
        'semantic_tags': semantic_tags,
        'semantic_colored': semantic_colored,
        'instance_raw': instance_raw,
        'drivability': drivability_with_lanes,
        'parallel_lanes': parallel_lanes_image,
        'road_pixels': np.sum(road_mask > 0),
        'lane_segments': len(road_lane_segments)
    }


def save_frame_outputs(output_dir, frame_id, images):
    """Save all frame outputs to organized subdirectories.
    
    Args:
        output_dir: Base output directory
        frame_id: Unique frame identifier
        images: Dict with keys: rgb, depth, semantic_tags, semantic_colored, 
                drivability, parallel_lanes
    """
    subdirs = {
        'rgb': 'rgb_camera',
        'depth': 'depth_camera',
        'semantic': 'semantic_camera',
        'drivability': 'drivability',
        'parallel_lanes': 'parallel_lanes',
        'instance': 'instance_camera',
    }
    
    # Create all subdirectories
    for subdir in subdirs.values():
        os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)
    
    # Save images
    cv2.imwrite(os.path.join(output_dir, subdirs['rgb'], f'{frame_id}.png'), 
                images['rgb'])
    cv2.imwrite(os.path.join(output_dir, subdirs['depth'], f'{frame_id}.png'), 
                np.clip(images['depth'], 0, 100) / 100.0 * 255.0)
    cv2.imwrite(os.path.join(output_dir, subdirs['semantic'], f'{frame_id}.png'), 
                images['semantic_tags'])
    cv2.imwrite(os.path.join(output_dir, subdirs['semantic'], f'{frame_id}_seg.png'), 
                images['semantic_colored'])
    cv2.imwrite(os.path.join(output_dir, subdirs['instance'], f'{frame_id}.png'),
                images['instance_raw'])
    cv2.imwrite(os.path.join(output_dir, subdirs['drivability'], f'{frame_id}.png'), 
                images['drivability'])
    cv2.imwrite(os.path.join(output_dir, subdirs['parallel_lanes'], f'{frame_id}.png'), 
                images['parallel_lanes'])
    
    print(f" Frame {frame_id} saved")


def parse_args():
    """Parse command-line arguments for map and collection settings."""
    parser = argparse.ArgumentParser(description="CARLA lane data collection")
    parser.add_argument(
        '--town',
        default=DEFAULT_TOWN,
        choices=sorted(LANE_WIDTH_CONFIG.keys()),
        help=f"Map to collect from (default: {DEFAULT_TOWN})",
    )
    parser.add_argument(
        '--max-frames',
        type=int,
        default=MAX_FRAMES,
        help=f"Number of frames to save (default: {MAX_FRAMES})",
    )
    parser.add_argument(
        '--output-dir',
        default=None,
        help="Output directory (default: camera_output_<town>)",
    )
    return parser.parse_args()


def main():
    actors = []
    client = None
    world = None
    args = parse_args()
    
    try:
        if args.max_frames <= 0:
            raise ValueError(f"--max-frames must be > 0, got {args.max_frames}")

        # Connect to CARLA
        print("Connecting to CARLA...")
        client = carla.Client('localhost', 2000)
        client.set_timeout(10.0)
        world = client.get_world()
        current_map_name = world.get_map().name.split('/')[-1]
        if current_map_name != args.town:
            print(f" Loading world {args.town}...")
            world = client.load_world(args.town)
        print(f" Connected (map={args.town})")
        
        # Enable synchronous mode
        print("Enabling synchronous mode...")
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = FIXED_DELTA_SECONDS
        world.apply_settings(settings)
        print(f" Synchronous mode enabled (delta={FIXED_DELTA_SECONDS}s)")
        
        # Get lane width for this map
        lane_width = get_lane_width(world)
        map_name = world.get_map().name.split('/')[-1]
        
        # Spawn vehicle
        print("Spawning vehicle...")
        blueprint_library = world.get_blueprint_library()
        vehicle_bp = blueprint_library.filter('vehicle.*')[0]
        vehicle_bp.set_attribute('role_name', 'hero')
        spawn_point = random.choice(world.get_map().get_spawn_points())
        vehicle = world.spawn_actor(vehicle_bp, spawn_point)
        actors.append(vehicle)
        print(f" Spawned {vehicle.type_id}")
        
        
        # Generate traffic
        print("Generating traffic...")
        traffic_manager, vehicles_list, walkers_list, walker_ids = generate_traffic(
            client, world, num_vehicles=NUM_VEHICLES, num_walkers=NUM_WALKERS
        )
        print(f" Traffic generated: {len(vehicles_list)} vehicles, {len(walkers_list)} walkers")
        
        # Set Traffic Manager to synchronous mode
        traffic_manager.set_synchronous_mode(True)
        print(" Traffic Manager synchronous mode enabled")

        print("Enabling autopilot for ego vehicle...")
        vehicle.set_autopilot(True, traffic_manager.get_port())

        for _ in range(10):
            world.tick()


        # Setup cameras
        print("Setting up cameras...")
        cameras, camera_sync, rgb_camera = setup_cameras(
            world, vehicle, IMAGE_WIDTH, IMAGE_HEIGHT, CAMERA_FOV
        )
        actors.extend(cameras)
        print(" Cameras ready")
        
        # Initialize metadata storage
        import json
        base_output_dir = args.output_dir or f'camera_output_{args.town}'
        os.makedirs(base_output_dir, exist_ok=True)
        meta_file_path = os.path.join(base_output_dir, 'meta.json')
        if os.path.exists(meta_file_path):
            try:
                with open(meta_file_path, 'r') as f:
                    metadata = json.load(f)
                if not isinstance(metadata, list):
                    metadata = []
            except Exception:
                metadata = []
        else:
            metadata = []
        
        # Data collection loop
        print(
            f"\nStarting data collection "
            f"(collecting {args.max_frames} frames every {COLLECTION_INTERVAL}s)..."
        )
        rgb_dir = os.path.join(base_output_dir, 'rgb_camera')
        os.makedirs(rgb_dir, exist_ok=True)
        existing_indices = []
        for filename in os.listdir(rgb_dir):
            if not filename.startswith(f"{map_name}_") or not filename.endswith(".png"):
                continue
            frame_suffix = filename.split("_")[-1].replace(".png", "")
            if frame_suffix.isdigit():
                existing_indices.append(int(frame_suffix))
        frame_count = (max(existing_indices) + 1) if existing_indices else 0
        if existing_indices:
            print(f" Resuming from frame {frame_count:04d} for {map_name}")

        # Track last saved frame position so stationary frames (e.g., waiting at red lights)
        # are not written repeatedly.
        last_saved_location = None
        for entry in reversed(metadata):
            if entry.get('map') != map_name:
                continue
            loc = entry.get('vehicle', {}).get('location', {})
            if {'x', 'y', 'z'}.issubset(loc):
                last_saved_location = carla.Location(
                    x=float(loc['x']), y=float(loc['y']), z=float(loc['z'])
                )
                break
        
        # Calculate ticks needed for collection interval
        ticks_per_interval = int(COLLECTION_INTERVAL / FIXED_DELTA_SECONDS)
        
        while frame_count < args.max_frames:
            # Wait for collection interval (in synchronous mode, advance simulation)

            print(f"\nWaiting {COLLECTION_INTERVAL}s (simulated time) before next collection...")
            for _ in range(ticks_per_interval):
                world.tick()
            
            # Clear old queued camera data to ensure fresh frames
            camera_sync.clear_queues()
            
            # Tick once to capture fresh data synchronized with current vehicle position
            world.tick()
            
            # Get camera data (should be from the tick we just made)
            if not camera_sync.get_synchronized_data(timeout=5.0):
                print(f"✗ Failed to get camera data")
                continue

            current_location = vehicle.get_location()
            if last_saved_location is not None:
                moved_distance = current_location.distance(last_saved_location)
                if moved_distance < MIN_MOVEMENT_DISTANCE:
                    print(
                        f"✗ Vehicle moved only {moved_distance:.2f}m "
                        f"(< {MIN_MOVEMENT_DISTANCE:.2f}m), skipping this frame..."
                    )
                    continue
            
            print(f"\nProcessing potential frame {frame_count + 1}/{args.max_frames}...")
            
            # Process frame and generate visualizations
            print("Processing images...")
            processed = process_single_frame(
                camera_sync, vehicle, world, world.get_map(), rgb_camera, lane_width
            )
            print(f" Found {processed['road_pixels']} road pixels")
            print(f" Detected {processed['lane_segments']} lane segments")
            
            # Check if lanes were actually painted (compare parallel_lanes with rgb)
            if np.array_equal(processed['parallel_lanes'], processed['rgb']):
                print("✗ No lanes detected (parallel_lanes identical to rgb), skipping this frame...")
                continue
            
            # Lanes detected! Collect metadata and save
            frame_metadata = collect_frame_metadata(vehicle, world, map_name, frame_count)
            frame_id = frame_metadata['id']
            metadata.append(frame_metadata)
            
            print(f"\n{'='*60}")
            print(f"✓ Saving frame {frame_count + 1}/{args.max_frames}: {frame_id}")
            print(f"{'='*60}")
            
            # Save outputs
            save_frame_outputs(base_output_dir, frame_id, processed)

            last_saved_location = carla.Location(
                x=current_location.x,
                y=current_location.y,
                z=current_location.z,
            )
            
            frame_count += 1
        
        # Save metadata to meta.json
        print(f"\nSaving metadata to {meta_file_path}...")
        with open(meta_file_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(" Metadata saved")

        print("\n" + "="*60)
        print(f" Data collection complete! {frame_count} frames saved to '{base_output_dir}/' directory")
        print("\nDirectory structure:")
        print(f"  {base_output_dir}/")
        print("    ├── meta.json")
        print("    ├── rgb_camera/")
        print("    ├── depth_camera/")
        print("    ├── semantic_camera/")
        print("    ├── drivability/")
        print("    └── parallel_lanes/")
        print("="*60)
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        print("\nCleaning up...")
        
        # Disable synchronous mode
        if world is not None:
            try:
                settings = world.get_settings()
                settings.synchronous_mode = False
                settings.fixed_delta_seconds = None
                world.apply_settings(settings)
                print(" Synchronous mode disabled")
            except:
                pass
        
        # Cleanup traffic
        if client is not None and world is not None:
            cleanup_traffic(client, world)
        
        # Cleanup ego vehicle and cameras
        for actor in actors:
            actor.destroy()
        
        print("Done!")


if __name__ == '__main__':
    main()
        