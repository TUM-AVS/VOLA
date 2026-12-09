"""
3D-2D projection utilities for CARLA camera.
Handles coordinate transformations between world, sensor, and pixel spaces.
"""

import numpy as np

try:
    import carla
except ImportError:
    pass


def build_intrinsic_matrix(image_width, image_height, fov):
    """Build camera intrinsic matrix K from FOV and image dimensions."""
    cx = image_width / 2.0
    cy = image_height / 2.0
    focal_length = image_width / (2.0 * np.tan(fov * np.pi / 360.0))
    
    return np.array([
        [focal_length, 0, cx],
        [0, focal_length, cy],
        [0, 0, 1]
    ])


def pixels_to_world(pixel_coords, depth_values, camera_transform, K):
    """
    Convert pixel coordinates with depth to 3D world coordinates.
    
    Args:
        pixel_coords: (u, v) pixel coordinates as (N, 2) array
        depth_values: Depth values in meters as (N,) array
        camera_transform: CARLA Transform of the camera
        K: 3x3 intrinsic matrix
    
    Returns:
        (N, 3) array of world coordinates [X, Y, Z]
    """
    if len(pixel_coords) == 0:
        return np.array([]).reshape(0, 3)
    
    u_coords = pixel_coords[:, 0]
    v_coords = pixel_coords[:, 1]
    Z = depth_values
    
    # Unproject to camera coordinates
    cx, cy = K[0, 2], K[1, 2]
    fx, fy = K[0, 0], K[1, 1]
    
    X_cam = (u_coords - cx) * Z / fx
    Y_cam = (v_coords - cy) * Z / fy
    Z_cam = Z
    
    # Camera to CARLA sensor coordinates
    # Camera: Z-forward, X-right, Y-down
    # CARLA: X-forward, Y-right, Z-up
    points_sensor = np.stack([
        Z_cam,   # X_sensor = Z_cam (forward)
        X_cam,   # Y_sensor = X_cam (right)
        -Y_cam   # Z_sensor = -Y_cam (up)
    ], axis=1)
    
    # Transform to world using CARLA's built-in method
    points_world = np.zeros_like(points_sensor)
    for i, sensor_point in enumerate(points_sensor):
        local_location = carla.Location(x=sensor_point[0], y=sensor_point[1], z=sensor_point[2])
        world_location = camera_transform.transform(local_location)
        points_world[i] = [world_location.x, world_location.y, world_location.z]
    
    return points_world


def world_to_pixels(world_points, camera_transform, K, image_width, image_height):
    """
    Project 3D world points to 2D pixel coordinates.
    
    Args:
        world_points: (N, 3) array of world coordinates
        camera_transform: CARLA Transform of the camera
        K: 3x3 intrinsic matrix
        image_width: Image width in pixels
        image_height: Image height in pixels
    
    Returns:
        List of (u, v) tuples for points visible in camera
    """
    if len(world_points) == 0:
        return []
    
    # World to sensor coordinates (inverse transform)
    inverse_matrix = camera_transform.get_inverse_matrix()
    sensor_points = []
    
    for world_point in world_points:
        world_vec = np.array([world_point[0], world_point[1], world_point[2], 1.0])
        sensor_vec = inverse_matrix @ world_vec
        sensor_points.append(sensor_vec[:3])
    
    sensor_points = np.array(sensor_points)
    
    # CARLA sensor to camera coordinates
    # CARLA: X-forward, Y-right, Z-up
    # Camera: Z-forward, X-right, Y-down
    camera_points = np.stack([
        sensor_points[:, 1],   # X_cam = Y_sensor (right)
        -sensor_points[:, 2],  # Y_cam = -Z_sensor (down)
        sensor_points[:, 0]    # Z_cam = X_sensor (forward)
    ], axis=1)
    
    # Filter points behind camera
    valid_mask = camera_points[:, 2] > 0.1
    if not valid_mask.any():
        return []
    
    valid_camera_points = camera_points[valid_mask]
    
    # Project to pixels
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    
    X, Y, Z = valid_camera_points[:, 0], valid_camera_points[:, 1], valid_camera_points[:, 2]
    u = (fx * X / Z) + cx
    v = (fy * Y / Z) + cy
    
    # Filter points outside image bounds
    pixel_coords = []
    for i in range(len(u)):
        u_val, v_val = int(round(u[i])), int(round(v[i]))
        if 0 <= u_val < image_width and 0 <= v_val < image_height:
            pixel_coords.append((u_val, v_val))
    
    return pixel_coords
