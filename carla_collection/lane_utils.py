"""Lane detection and visualization for CARLA road networks."""

import numpy as np
import cv2
import pickle
import matplotlib.pyplot as plt

try:
    import carla
except ImportError:
    pass

from projection import build_intrinsic_matrix, world_to_pixels, pixels_to_world


def detect_road_lanes(road_mask, depth_array, camera_transform, world_map, 
                      image_width, image_height, fov, vehicle=None, downsample=10):
    """Detect road lanes from camera view and return 3D points + lane segments."""
    v_coords, u_coords = np.where(road_mask == 255)
    if len(u_coords) == 0:
        return np.array([]).reshape(0, 3), {}
    
    K = build_intrinsic_matrix(image_width, image_height, fov)
    pixel_coords = np.stack([u_coords, v_coords], axis=1)
    depth_values = depth_array[v_coords, u_coords]
    points_3d = pixels_to_world(pixel_coords, depth_values, camera_transform, K)
    
    road_lane_segments = {}
    for point in points_3d[::downsample]:
        location = carla.Location(x=float(point[0]), y=float(point[1]), z=float(point[2]))
        waypoint = world_map.get_waypoint(location, project_to_road=True)
        if waypoint:
            lane_key = (waypoint.road_id, waypoint.section_id, waypoint.lane_id)
            if lane_key not in road_lane_segments:
                road_lane_segments[lane_key] = waypoint.transform.rotation.yaw
    
    # Always include vehicle's current lane even if not visible in camera
    if vehicle is not None:
        vehicle_location = vehicle.get_location()
        vehicle_wp = world_map.get_waypoint(vehicle_location, project_to_road=True)
        if vehicle_wp:
            vehicle_lane_key = (vehicle_wp.road_id, vehicle_wp.section_id, vehicle_wp.lane_id)
            if vehicle_lane_key not in road_lane_segments:
                road_lane_segments[vehicle_lane_key] = vehicle_wp.transform.rotation.yaw
            
            # Add all same-direction lanes in the same road section
            vehicle_lane_sign = 1 if vehicle_wp.lane_id > 0 else -1
            for wp in world_map.generate_waypoints(2):
                if wp.road_id == vehicle_wp.road_id and wp.section_id == vehicle_wp.section_id:
                    if wp.lane_type == carla.LaneType.Driving and (wp.lane_id * vehicle_lane_sign) > 0:
                        lane_key = (wp.road_id, wp.section_id, wp.lane_id)
                        if lane_key not in road_lane_segments:
                            road_lane_segments[lane_key] = wp.transform.rotation.yaw
    
    return points_3d, road_lane_segments


def paint_lanes_on_image(rgb_image, road_mask, road_lane_segments, world_map,
                         camera_transform, image_width, image_height, fov,
                         lane_width=3.5, alpha=0.4):
    """Paint all detected lanes with random colors for debugging."""
    overlay = rgb_image.copy()
    # overlay = np.zeros_like(rgb_image)
    K = build_intrinsic_matrix(image_width, image_height, fov)
    waypoints_by_lane = _get_waypoints_by_lane(world_map, road_lane_segments)
    
    np.random.seed(42)
    lane_colors = {}
    
    for lane_key, waypoints in waypoints_by_lane.items():
        if len(waypoints) < 2:
            continue
        lane_id = lane_key[2]
        if lane_id not in lane_colors:
            lane_colors[lane_id] = tuple(np.random.randint(0, 256, 3).tolist())
        
        sorted_waypoints = sorted(waypoints, key=lambda wp: wp.s)
        _draw_lane(overlay, sorted_waypoints, 
                  camera_transform, K, image_width, image_height, lane_width, lane_colors[lane_id])
    
    # Blend lanes with road mask first
    result = _blend(overlay, rgb_image, road_mask, alpha)
    
    # Add segment labels on top (after blending so they're not masked out)
    for lane_key, waypoints in waypoints_by_lane.items():
        if len(waypoints) >= 2:
            sorted_waypoints = sorted(waypoints, key=lambda wp: wp.s)
            _add_segment_label(result, lane_key, sorted_waypoints, camera_transform, K, 
                              image_width, image_height)
    
    return result


def paint_parallel_lanes_on_image(rgb_image, vehicle, world_map, camera_transform,
                                   image_width, image_height, fov, road_mask,
                                   road_lane_segments, search_distance=300.0, 
                                   lane_width=3.5, alpha=0.5, save_data=False, output_file='camera_output/lane_data.pkl'):
    """Paint lanes using chain-based connectivity: green (current) -> yellow (changeable) -> orange (unreachable) -> red (all).
    
    If save_data=True, saves tier and chain information to output_file for interactive GUI.
    """
    vehicle_location = vehicle.get_location()
    vehicle_wp = world_map.get_waypoint(vehicle_location, project_to_road=True)
    
    if not vehicle_wp or _is_junction(vehicle_wp):
        print('I am in a junction')
        return rgb_image
    
    print(f"am I in a functional junction? False")
    print(f"my current position: {vehicle_wp.road_id}, {vehicle_wp.section_id}, {vehicle_wp.lane_id}")
    
    waypoints_by_lane = _get_waypoints_by_lane(world_map, road_lane_segments)
    
    # Phase 1: Lane Categorization
    categories = _categorize_lanes(vehicle_wp, road_lane_segments, waypoints_by_lane)
    print(f"Current lanes: {categories['current']}")
    print(f"Changeable lanes: {categories['changeable']}")
    print(f"Unreachable lanes: {categories['unreachable']}")
    
    # Phase 2: Global Path Expansion
    all_chains = {}
    for category in ['current', 'changeable', 'unreachable']:
        all_chains[category] = []
        for lane_key in categories[category]:
            print("the lane key is", lane_key)
            chains = _generate_forward_chains(lane_key, waypoints_by_lane, road_lane_segments, 
                                              max_dist=search_distance, step=2)
            all_chains[category].extend(chains)
            print(f"Generated {len(chains)} chains for {category} lane {lane_key}")

    # Phase 3: Layered Continuous Rendering with Clear Colors
    # overlay = rgb_image.copy()
    overlay = np.zeros_like(rgb_image)
    K = build_intrinsic_matrix(image_width, image_height, fov)
    
    # Define clear colors: green, yellow, orange, red (BGR format)
    color_green = (0, 255, 0)      # Current lane
    color_yellow = (0, 255, 255)   # Changeable lanes
    color_orange = (0, 165, 255)   # Unreachable lanes
    color_red = (0, 0, 255)        # All visible segments (base)
    
    # Layer 1: Base - paint ALL road pixels red (all visible segments)
    mask_3ch = cv2.cvtColor(road_mask, cv2.COLOR_GRAY2BGR)
    overlay[mask_3ch[:,:,0] == 255] = color_red
    
    # Layer 2: Unreachable chains (orange)
    for chain in all_chains['unreachable']:
        if len(chain) >= 2:
            _draw_lane(overlay, chain, camera_transform, K, image_width, image_height, 
                      lane_width, color_orange)
    
    # Layer 3: Changeable chains (yellow)
    for chain in all_chains['changeable']:
        if len(chain) >= 2:
            _draw_lane(overlay, chain, camera_transform, K, image_width, image_height, 
                      lane_width, color_yellow)
    
    # Layer 4: Current path (green - highest priority)
    for chain in all_chains['current']:
        if len(chain) >= 2:
            _draw_lane(overlay, chain, camera_transform, K, image_width, image_height, 
                      lane_width, color_green)
        else:
            print(f"Warning: Current lane chain too short to draw.")
            print(chain)
    
    # Save tier and chain data for interactive GUI
    if save_data:
        _save_lane_data(all_chains, waypoints_by_lane, camera_transform, K, 
                       image_width, image_height, lane_width, output_file)
    
    # return _blend(overlay, rgb_image, road_mask, alpha)
    return overlay


def _categorize_lanes(vehicle_wp, road_lane_segments, waypoints_by_lane):
    """Phase 1: Categorize lanes into current, changeable, and unreachable based on legal lane changes."""
    current_key = (vehicle_wp.road_id, vehicle_wp.section_id, vehicle_wp.lane_id)
    
    # Get all same-direction lanes in current road section
    # Same direction: lane_id × vehicle_lane_id > 0
    same_direction = []
    for lane_key in road_lane_segments.keys():
        road_id, section_id, lane_id = lane_key
        if road_id == vehicle_wp.road_id and section_id == vehicle_wp.section_id:
            if (lane_id * vehicle_wp.lane_id) > 0:
                same_direction.append(lane_key)
    
    # Get changeable lane IDs (including current)
    changeable_ids = _get_changeable_lane_ids(vehicle_wp, road_lane_segments)
    
    # Categorize
    current = [current_key] if current_key in same_direction else []
    changeable = [k for k in same_direction if k[2] in changeable_ids and k != current_key]
    unreachable = [k for k in same_direction if k[2] not in changeable_ids]
    
    return {
        'current': current,
        'changeable': changeable,
        'unreachable': unreachable
    }


def _generate_forward_chains(start_lane_key, waypoints_by_lane, road_lane_segments, max_dist=100.0, step=0.5):
    """Phase 2: Generate all forward-reachable chains from a starting lane, creating unique chains for each branch."""
    if start_lane_key not in waypoints_by_lane or not waypoints_by_lane[start_lane_key]:
        return []
    
    # Start from the first waypoint in the lane
    is_positive = start_lane_key[2] > 0
    start_wp = sorted(waypoints_by_lane[start_lane_key], key=lambda wp: wp.s, reverse=is_positive)[0]
    # start_wp = sorted(waypoints_by_lane[start_lane_key], key=lambda wp: wp.s)[0]
    
    # BFS to generate chains, handling branches
    chains = []
    queue = [([start_wp], 0.0)]  # (chain, accumulated_distance)
    
    while queue:
        chain, dist = queue.pop(0)
        current_wp = chain[-1]
  
        
        # Stop if we've reached max distance
        if dist >= max_dist:
            chains.append(chain)
            continue
        
        # Get next waypoints
        next_wps = current_wp.next(step)
        
        # If no next waypoints, finalize this chain
        if not next_wps:
            chains.append(chain)
            continue
        
        # For each branch, create a unique chain
        for next_wp in next_wps:
            new_chain = chain + [next_wp]
            queue.append((new_chain, dist + step))
    return chains


def _get_changeable_lane_ids(vehicle_wp, road_lane_segments):
    """Get lane IDs reachable via legal lane changes (including current lane)."""
    reachable = {vehicle_wp.lane_id}
    
    # Check left
    wp = vehicle_wp
    while True:
        if wp.lane_change in [carla.LaneChange.NONE, carla.LaneChange.Right]:
            break
        left = wp.get_left_lane()
        if not left or left.lane_type != carla.LaneType.Driving:
            break
        key = (left.road_id, left.section_id, left.lane_id)
        if key not in road_lane_segments:
            break
        reachable.add(left.lane_id)
        wp = left
    
    # Check right
    wp = vehicle_wp
    while True:
        if wp.lane_change in [carla.LaneChange.NONE, carla.LaneChange.Left]:
            break
        right = wp.get_right_lane()
        if not right or right.lane_type != carla.LaneType.Driving:
            break
        key = (right.road_id, right.section_id, right.lane_id)
        if key not in road_lane_segments:
            break
        reachable.add(right.lane_id)
        wp = right
    
    return reachable



def _is_junction(wp, dist=5.0):
    """Check if waypoint is in a junction based on three conditions:
    1. waypoint.is_junction is True
    2. next() returns more than 1 waypoint
    3. previous() returns more than 1 waypoint
    """
    # Condition 1: Check is_junction attribute
    # if wp.is_junction:
    #     print("it is in a junction")
    #     return True
    
    # Condition 2: Check if next() has multiple waypoints
    if len(wp.next(dist)) > 1:
        print("next has multiple waypoints")
        return True
    
    # Condition 3: Check if previous() has multiple waypoints
    if len(wp.previous(dist)) > 1:
        print("previous has multiple waypoints")
        return True
    
    return False


def _get_waypoints_by_lane(world_map, road_lane_segments):
    """Group all waypoints by lane key."""
    grouped = {}
    for wp in world_map.generate_waypoints(2):
        key = (wp.road_id, wp.section_id, wp.lane_id)
        if key in road_lane_segments:
            grouped.setdefault(key, []).append(wp)
    return grouped


def _draw_lane(overlay, waypoints, camera_transform, K, w, h, lane_width, color):
    """Draw lane by connecting waypoint pairs as filled quads."""
    for i in range(len(waypoints) - 1):
        quad = _lane_quad(waypoints[i], waypoints[i + 1], lane_width)
        pixels = _project_quad(quad, camera_transform, K, w, h)
        if pixels:
            cv2.fillPoly(overlay, [np.array(pixels, dtype=np.int32)], color)

def _lane_quad(wp1, wp2, width):
    """Compute 4 corners of lane segment between two waypoints."""
    half = width / 2.0
    corners = []
    for wp in [wp1, wp2]:
        r = wp.transform.get_right_vector()
        loc = wp.transform.location
        left = [loc.x - r.x * half, loc.y - r.y * half, loc.z - r.z * half]
        right = [loc.x + r.x * half, loc.y + r.y * half, loc.z + r.z * half]
        corners.extend([left, right] if not corners else [right, left])
    return np.array(corners)


def _project_quad(corners, cam_transform, K, w, h):
    """Project 4 3D corners to 2D pixels, return None if any behind camera."""
    inv = cam_transform.get_inverse_matrix()
    pixels = []
    for c in corners:
        world = np.array([c[0], c[1], c[2], 1.0])
        sensor = (inv @ world)[:3]
        # CARLA camera coords: forward=sensor[0], right=sensor[1], down=-sensor[2]
        X, Y, Z = sensor[1], -sensor[2], sensor[0]
        if Z < 0.1:
            return None
        u = int(round((K[0, 0] * X / Z) + K[0, 2]))
        v = int(round((K[1, 1] * Y / Z) + K[1, 2]))
        pixels.append((u, v))
    return pixels


def _add_segment_label(overlay, lane_key, waypoints, camera_transform, K, w, h):
    if not waypoints:
        return
    
    # 1. Increase height offset to clear road surface (e.g., 1.5 to 2.0 meters)
    mid_wp = waypoints[len(waypoints) // 2]
    loc = mid_wp.transform.location
    world_point = np.array([loc.x, loc.y, loc.z + 1.5, 1.0]) 
    
    # 2. Get Camera-Relative Coordinates
    inv = camera_transform.get_inverse_matrix()
    sensor_points = inv @ world_point
    
    # Carla Camera Space: X=forward, Y=right, Z=up
    # To Screen Space: x_s = Y, y_s = -Z, depth = X
    dist_x = sensor_points[0]
    dist_y = sensor_points[1]
    dist_z = sensor_points[2]
    
    if dist_x < 0.1:  # Behind camera
        return
    
    # 3. Project to pixels
    u = int((K[0, 0] * dist_y / dist_x) + K[0, 2])
    v = int((K[1, 1] * -dist_z / dist_x) + K[1, 2])
    
    if 0 <= u < w and 0 <= v < h:
        road_id, section_id, lane_id = lane_key
        label = f"R{road_id}S{section_id}L{lane_id}"
        
        # 4. Increase font size and thickness
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6  # Increased from 0.4
        thickness = 2    # Increased from 1
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        
        # Draw background and text
        cv2.rectangle(overlay, (u - 5, v - text_h - 5), (u + text_w + 5, v + baseline + 5),
                     (255, 255, 255), -1)
        cv2.putText(overlay, label, (u, v), font, font_scale, (0, 0, 200), thickness, cv2.LINE_AA)

def _blend(overlay, rgb, mask, alpha):
    """Blend overlay with RGB image, masked to road areas."""
    mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    blended = cv2.addWeighted(overlay, alpha, rgb, 1 - alpha, 0)
    return np.where(mask_3ch == 255, blended, rgb)


def _save_lane_data(all_chains, waypoints_by_lane, camera_transform, K, w, h, lane_width, output_file):
    """Save tier and chain data (waypoints only) for interactive GUI.
    
    GUI can use _lane_quad and _project_quad to render on-demand.
    """
    import os
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    tier_data = []
    
    # Define clear colors: green, yellow, orange, red (BGR format)
    color_green = (0, 255, 0)      # Current lane
    color_yellow = (0, 255, 255)   # Changeable lanes
    color_orange = (0, 165, 255)   # Unreachable lanes
    color_red = (0, 0, 255)        # All visible segments (base)
    
    # Process each tier in order: green (current), yellow (changeable), orange (unreachable), red (all visible)
    tiers = [
        ('current', all_chains['current'], color_green),
        ('changeable', all_chains['changeable'], color_yellow),
        ('unreachable', all_chains['unreachable'], color_orange),
        ('all_visible', list(waypoints_by_lane.values()), color_red)
    ]
    
    for tier_name, chains, color in tiers:
        for chain_idx, chain in enumerate(chains):
            if len(chain) < 2:
                continue
            
            # Save waypoint data for the entire chain
            waypoint_data = []
            for wp in chain:
                loc = wp.transform.location
                rot = wp.transform.rotation
                waypoint_data.append({
                    'location': {'x': float(loc.x), 'y': float(loc.y), 'z': float(loc.z)},
                    'rotation': {'pitch': float(rot.pitch), 'yaw': float(rot.yaw), 'roll': float(rot.roll)},
                    's': float(wp.s)
                })
            
            tier_data.append({
                'tier': tier_name,
                'color': color,
                'chain_idx': chain_idx,
                'waypoints': waypoint_data
            })
    
    # Extract serializable data from camera_transform
    cam_matrix = np.array(camera_transform.get_matrix())
    
    # Save to file
    with open(output_file, 'wb') as f:
        pickle.dump({
            'tier_data': tier_data,
            'camera_matrix': cam_matrix,
            'K': K,
            'width': w,
            'height': h,
            'lane_width': lane_width
        }, f)
    
    print(f" Saved lane interaction data to {output_file}")
