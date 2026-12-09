"""
Dataset Processor Flask Application

Two-step pipeline per frame:
1. Crop a shared region for all sensors.
2. Flood-fill and recolor lane markings.
"""

from flask import Flask, render_template, jsonify, request
from pathlib import Path
from typing import Optional
import base64
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from camera_processor import DRIVABILITY_GROUPS

app = Flask(__name__)

CAMERA_OUTPUT = Path(__file__).parent / "camera_output_Town05"
META_FILE = CAMERA_OUTPUT / "meta.json"
IMAGE_TYPES = ("rgb_camera", "depth_camera", "semantic_camera", "instance_camera", "drivability", "parallel_lanes")
PROCESSING_STEPS = ("cropping", "lane_checking", "drivability_checking")


# ============================================================================
# JSON helpers
# ============================================================================

def read_json(path: Path, default):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ============================================================================
# Metadata helpers
# ============================================================================

def ensure_processing(frame: dict) -> dict:
    processing = frame.get("processing") or {}
    for step in PROCESSING_STEPS:
        processing.setdefault(step, False)
    frame["processing"] = processing
    return frame


def normalize_metadata(metadata: list) -> list:
    for frame in metadata:
        ensure_processing(frame)
    return metadata


def load_metadata() -> list:
    return normalize_metadata(read_json(META_FILE, []))


def save_metadata(metadata: list) -> None:
    write_json(META_FILE, metadata)


def find_frame(metadata: list, frame_id: str) -> Optional[dict]:
    return next((item for item in metadata if item.get("id") == frame_id), None)


def count_processed_frames(metadata: list) -> int:
    return sum(
        1
        for item in metadata
        if all(item.get("processing", {}).get(step, False) for step in PROCESSING_STEPS)
    )


def list_towns(metadata: list) -> list:
    return sorted({item.get("map") for item in metadata if item.get("map")})

def list_drivability_colors() -> list:
    items = []
    for group_num in sorted(DRIVABILITY_GROUPS.keys()):
        group_info = DRIVABILITY_GROUPS[group_num]
        items.append(
            {
                "group": group_num,
                "name": group_info["label"],
                "color": list(group_info["color"]),
            }
        )
    return items


# ============================================================================
# Image helpers
# ============================================================================

def image_path(frame_id: str, image_type: str, processed: bool = False) -> Path:
    suffix = "_processed.png" if processed else ".png"
    return CAMERA_OUTPUT / image_type / f"{frame_id}{suffix}"


def read_image(path: Path):
    return cv2.imread(str(path))


def encode_image(img) -> str:
    _, buffer = cv2.imencode(".png", img)
    return base64.b64encode(buffer).decode("utf-8")


def decode_image(base64_str: str):
    img_data = base64.b64decode(base64_str)
    img_array = np.frombuffer(img_data, np.uint8)
    return cv2.imdecode(img_array, cv2.IMREAD_UNCHANGED)


def load_image_data(frame_id: str, image_type: str, prefer_processed: bool = False):
    paths = [
        (image_path(frame_id, image_type, True), True),
        (image_path(frame_id, image_type, False), False),
    ]
    if not prefer_processed:
        paths = list(reversed(paths))

    for path, is_processed in paths:
        if not path.exists():
            continue
        img = read_image(path)
        if img is None:
            continue
        return {"data": encode_image(img), "shape": img.shape[:2], "processed": is_processed}
    return None


def process_images_for_frame(frame_id: str, operation, use_processed_source: bool = False) -> dict:
    results = {}
    for image_type in IMAGE_TYPES:
        source_path = image_path(frame_id, image_type, processed=use_processed_source)
        if not source_path.exists():
            continue

        img = read_image(source_path)
        if img is None:
            continue

        processed_img = operation(img, image_type)
        output_path = image_path(frame_id, image_type, processed=True)
        cv2.imwrite(str(output_path), processed_img)
        results[image_type] = encode_image(processed_img)
    return results


def list_frame_paths(frame_id: str):
    for image_type in IMAGE_TYPES:
        yield image_path(frame_id, image_type, processed=False)
        yield image_path(frame_id, image_type, processed=True)


def get_lane_image(frame_id: str, image_type: str):
    path = image_path(frame_id, image_type, processed=True)
    if not path.exists():
        path = image_path(frame_id, image_type, processed=False)
    if not path.exists():
        return None
    return read_image(path)


def get_reachability_colors():
    cmap = plt.get_cmap("RdYlGn_r")
    a_rgba = cmap(0.0 / 6.0)
    b_rgba = cmap(1.0 / 6.0)
    a = (int(a_rgba[2] * 255), int(a_rgba[1] * 255), int(a_rgba[0] * 255))
    b = (int(b_rgba[2] * 255), int(b_rgba[1] * 255), int(b_rgba[0] * 255))
    a1_rgba = tuple(a_rgba[i] * 0.75 + b_rgba[i] * 0.25 for i in range(3))
    a2_rgba = tuple(a_rgba[i] * 0.50 + b_rgba[i] * 0.50 for i in range(3))
    a3_rgba = tuple(a_rgba[i] * 0.25 + b_rgba[i] * 0.75 for i in range(3))
    a1 = (int(a1_rgba[2] * 255), int(a1_rgba[1] * 255), int(a1_rgba[0] * 255))
    a2 = (int(a2_rgba[2] * 255), int(a2_rgba[1] * 255), int(a2_rgba[0] * 255))
    a3 = (int(a3_rgba[2] * 255), int(a3_rgba[1] * 255), int(a3_rgba[0] * 255))
    return a, a1, a2, a3


def replace_lane_colors(image):
    color_a, color_a1, color_a2, color_a3 = get_reachability_colors()
    result = image.copy()
    color_green = np.array([0, 255, 0], dtype=np.uint8)
    color_yellow = np.array([0, 255, 255], dtype=np.uint8)
    color_orange = np.array([0, 165, 255], dtype=np.uint8)
    color_red = np.array([0, 0, 255], dtype=np.uint8)

    mask_red = np.all(image == color_red, axis=-1)
    result[mask_red] = color_a3

    mask_orange = np.all(image == color_orange, axis=-1)
    result[mask_orange] = color_a2

    mask_yellow = np.all(image == color_yellow, axis=-1)
    result[mask_yellow] = color_a1

    mask_green = np.all(image == color_green, axis=-1)
    result[mask_green] = color_a
    return result


def road_mask_from_instance_camera(instance_img):
    """Create binary mask for drivable road surface from instance camera.
    
    The instance camera stores semantic ID in the R channel (BGR format, so index 2).
    Includes Roads (1) and RoadLines (24).
    Returns binary mask with True for road, False for non-road.
    """
    # Extract R channel which contains semantic ID (BGR format)
    semantic_channel = instance_img[:, :, 2]
    # Create mask for roads (1) and road lines (24)
    return (semantic_channel == 1) | (semantic_channel == 24)


def apply_lane_overlay_to_drivability(parallel_lanes_img, drivability_img, instance_img):
    """Apply lane gradient overlay to drivability image using instance camera for road mask."""
    parallel_lanes_gradient = replace_lane_colors(parallel_lanes_img)
    road_mask = road_mask_from_instance_camera(instance_img)
    mask_3ch = np.repeat(road_mask[:, :, None], 3, axis=2)
    return np.where(mask_3ch, parallel_lanes_gradient, drivability_img)


# ============================================================================
# Image processing operations
# ============================================================================

def crop_and_resize(img, crop_rect):
    """Crop image to rectangle and resize back to original dimensions."""
    x, y, w, h = crop_rect
    orig_h, orig_w = img.shape[:2]
    cropped = img[y:y + h, x:x + w]
    return cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


def flood_fill_region(img, start_x, start_y, only_above: bool = True):
    """Flood fill from point and return mask, count, and original color."""
    h, w = img.shape[:2]
    if not (0 <= start_x < w and 0 <= start_y < h):
        return None, 0, None

    original_color = img[start_y, start_x].tolist() if len(img.shape) == 3 else [img[start_y, start_x]] * 3
    mask = np.zeros((h + 2, w + 2), np.uint8)
    img_copy = img.copy()

    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY
    cv2.floodFill(
        img_copy,
        mask,
        (start_x, start_y),
        0,
        loDiff=(0, 0, 0),
        upDiff=(0, 0, 0),
        flags=flags,
    )

    filled_mask = mask[1:-1, 1:-1]
    if only_above:
        filled_mask[start_y:, :] = 0
    pixel_count = int(np.sum(filled_mask > 0))
    return filled_mask, pixel_count, original_color


def create_instance_mask(img, target_x, target_y):
    """Create mask for all pixels matching color at target coordinates."""
    h, w = img.shape[:2]
    if not (0 <= target_x < w and 0 <= target_y < h):
        return None, 0, None
    
    target_color = img[target_y, target_x].tolist()
    mask = np.all(img == target_color, axis=-1).astype(np.uint8) * 255
    count = int(np.sum(mask > 0))
    return mask, count, target_color


def apply_colored_masks(img, masks_with_colors):
    """Apply multiple colored masks to image."""
    h, w = img.shape[:2]
    result = img.copy()

    for item in masks_with_colors:
        mask_b64 = item.get("mask")
        color = item.get("color")
        if not mask_b64 or not color:
            continue

        mask = decode_image(mask_b64)
        if mask is None or mask.shape[:2] != (h, w):
            continue

        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

        colored_layer = np.zeros_like(result)
        colored_layer[:] = tuple(color)
        mask_3ch = cv2.merge([mask, mask, mask])
        result = np.where(mask_3ch > 0, colored_layer, result)
    return result


# ============================================================================
# Routes - Data queries
# ============================================================================

@app.route("/")
def index():
    metadata = load_metadata()
    return render_template(
        "index.html",
        towns=list_towns(metadata),
        total_frames=len(metadata),
        processed_frames=count_processed_frames(metadata),
        processing_steps=PROCESSING_STEPS,
        drivability_colors=list_drivability_colors(),
    )


@app.route("/api/towns")
def api_get_towns():
    return jsonify(list_towns(load_metadata()))


@app.route("/api/town/<town>/frames")
def api_get_frames_by_town(town):
    metadata = load_metadata()
    frames = sorted([item["id"] for item in metadata if item.get("map") == town])
    return jsonify(frames)


@app.route("/api/frames")
def api_get_all_frames():
    return jsonify(load_metadata())


# ============================================================================
# Routes - Frame status
# ============================================================================

@app.route("/api/frame/<frame_id>/status")
def api_get_frame_status(frame_id):
    metadata = load_metadata()
    frame = find_frame(metadata, frame_id)
    if not frame:
        return jsonify({"error": "Frame not found"}), 404

    processing = ensure_processing(frame).get("processing", {})
    current_step = next((step for step in PROCESSING_STEPS if not processing.get(step, False)), None)
    return jsonify({"frame_id": frame_id, "processing": processing, "current_step": current_step})


@app.route("/api/frame/<frame_id>/status", methods=["POST"])
def api_update_frame_status(frame_id):
    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "Invalid JSON data"}), 400

    step = data.get("step")
    completed = bool(data.get("completed", False))
    if step not in PROCESSING_STEPS:
        return jsonify({"error": f"Invalid step: {step}"}), 400

    metadata = load_metadata()
    frame = find_frame(metadata, frame_id)
    if not frame:
        return jsonify({"error": "Frame not found"}), 404

    processing = ensure_processing(frame).get("processing", {})
    processing[step] = completed
    frame["processing"] = processing
    save_metadata(metadata)

    return jsonify(
        {
            "success": True,
            "processed_count": count_processed_frames(metadata),
            "total_frames": len(metadata),
        }
    )


# ============================================================================
# Routes - Image access
# ============================================================================

@app.route("/api/frame/<frame_id>/<image_type>")
def api_get_image(frame_id, image_type):
    if image_type not in IMAGE_TYPES:
        return jsonify({"error": "Invalid image type"}), 400

    prefer_processed = request.args.get("processed", "false").lower() == "true"
    img_data = load_image_data(frame_id, image_type, prefer_processed=prefer_processed)
    if not img_data:
        return jsonify({"error": "Image not found"}), 404
    return jsonify(img_data)


@app.route("/api/frame/<frame_id>/has-processed")
def api_has_processed_images(frame_id):
    has_processed = any(
        image_path(frame_id, image_type, processed=True).exists() for image_type in IMAGE_TYPES
    )
    return jsonify({"has_processed": has_processed})


# ============================================================================
# Routes - Image processing
# ============================================================================

@app.route("/api/crop", methods=["POST"])
def api_crop_images():
    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "Invalid JSON data"}), 400

    frame_id = data.get("frame_id")
    crop_data = data.get("crop")
    if not frame_id or not crop_data:
        return jsonify({"error": "Missing frame_id or crop data"}), 400

    try:
        crop_rect = (
            int(crop_data["x"]),
            int(crop_data["y"]),
            int(crop_data["width"]),
            int(crop_data["height"]),
        )
        results = process_images_for_frame(
            frame_id,
            lambda img, _: crop_and_resize(img, crop_rect),
            use_processed_source=False,
        )
        return jsonify({"success": True, "message": f"Cropped {len(results)} images", "results": results})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/frame/<frame_id>/save-processed", methods=["POST"])
def api_save_processed_copies(frame_id):
    results = process_images_for_frame(
        frame_id,
        lambda img, _: img,
        use_processed_source=False,
    )
    return jsonify({"success": True, "message": f"Saved {len(results)} processed copies", "results": results})


@app.route("/api/frame/<frame_id>/revert", methods=["POST"])
def api_revert_to_original(frame_id):
    deleted = 0
    errors = []
    for image_type in IMAGE_TYPES:
        path = image_path(frame_id, image_type, processed=True)
        if not path.exists():
            continue
        try:
            path.unlink()
            deleted += 1
        except Exception as exc:
            errors.append(f"Failed to delete {image_type}: {str(exc)}")

    return jsonify(
        {
            "success": True,
            "message": f"Reverted {deleted} images" + (f" (errors: {len(errors)})" if errors else ""),
            "errors": errors,
        }
    )


# ============================================================================
# Routes - Lane processing
# ============================================================================

def _handle_mask_request(frame_id, image_type, mask_func, request_data=None, **kwargs):
    """Generic handler for mask generation requests."""
    if request_data is None:
        request_data = request.get_json(force=True)
    if not request_data:
        return jsonify({"error": "Invalid JSON data"}), 400

    try:
        x = int(request_data.get("x"))
        y = int(request_data.get("y"))
    except (ValueError, TypeError, AttributeError) as exc:
        return jsonify({"error": f"Invalid data format: {str(exc)}"}), 400

    prefer_processed = kwargs.get("prefer_processed", True)
    img_data = load_image_data(frame_id, image_type, prefer_processed=prefer_processed)
    if not img_data:
        return jsonify({"error": f"{image_type} image not found"}), 404

    img = decode_image(img_data["data"])
    result = mask_func(img, x, y, **{k: v for k, v in kwargs.items() if k != "prefer_processed"})
    
    mask, count, original_color = result
    if mask is None:
        return jsonify({"error": "Invalid coordinates"}), 400

    response = {
        "mask": encode_image(mask),
        "count": int(count),
        "x": int(x),
        "y": int(y),
        "original_color": original_color,
    }
    
    # Add semantic_id for instance masks
    if len(result) > 3 or (isinstance(original_color, list) and len(original_color) == 3):
        if image_type == "instance_camera":
            response["semantic_id"] = int(original_color[2]) if isinstance(original_color, list) else 0
    
    return jsonify(response)


@app.route("/api/frame/<frame_id>/flood-fill", methods=["POST"])
def api_flood_fill(frame_id):
    """Flood fill from point on parallel lanes image."""
    data = request.get_json(force=True)
    only_above = data.get("only_above", True) if data else True
    return _handle_mask_request(
        frame_id, 
        "parallel_lanes", 
        flood_fill_region,
        request_data=data,
        only_above=only_above,
        prefer_processed=True
    )


@app.route("/api/frame/<frame_id>/apply-lane-masks", methods=["POST"])
def api_apply_lane_masks(frame_id):
    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "Invalid JSON data"}), 400

    masks_with_colors = data.get("masksWithColors", [])
    if not masks_with_colors:
        return jsonify({"error": "No masks provided"}), 400

    # Load parallel lanes image
    parallel_lanes_img = get_lane_image(frame_id, "parallel_lanes")
    
    # Load base drivability image
    base_drivability_path = image_path(frame_id, "drivability", processed=False)
    base_drivability_img = read_image(base_drivability_path) if base_drivability_path.exists() else None
    if base_drivability_img is None:
        base_drivability_img = get_lane_image(frame_id, "drivability")
    
    # Load instance camera for road mask (contains semantic IDs in R channel)
    instance_img = get_lane_image(frame_id, "instance_camera")
    
    if parallel_lanes_img is None or base_drivability_img is None or instance_img is None:
        return jsonify({"error": "Required images not found"}), 404

    parallel_lanes_result = apply_colored_masks(parallel_lanes_img, masks_with_colors)
    drivability_with_lanes = apply_lane_overlay_to_drivability(parallel_lanes_result, base_drivability_img, instance_img)

    cv2.imwrite(str(image_path(frame_id, "parallel_lanes", processed=True)), parallel_lanes_result)
    cv2.imwrite(str(image_path(frame_id, "drivability", processed=True)), drivability_with_lanes)

    return jsonify(
        {
            "success": True,
            "message": "Applied lane masks to parallel_lanes and drivability images",
            "results": {
                "parallel_lanes": encode_image(parallel_lanes_result),
                "drivability": encode_image(drivability_with_lanes),
            },
        }
    )


# ============================================================================
# Routes - Frame management
# ============================================================================

@app.route("/api/frame/<frame_id>/delete", methods=["POST"])
def api_delete_frame(frame_id):
    deleted = 0
    errors = []
    for path in list_frame_paths(frame_id):
        if not path.exists():
            continue
        try:
            path.unlink()
            deleted += 1
        except Exception as exc:
            errors.append(f"Failed to delete {path}: {str(exc)}")

    metadata = [item for item in load_metadata() if item.get("id") != frame_id]
    save_metadata(metadata)

    return jsonify(
        {
            "success": True,
            "message": f"Deleted {deleted} images" + (f" (errors: {len(errors)})" if errors else ""),
            "errors": errors,
        }
    )


# ============================================================================
# Routes - Lane points and Drivability points
# ============================================================================

def _get_points(frame_id, points_key):
    """Generic handler for getting points from frame metadata."""
    metadata = load_metadata()
    frame = find_frame(metadata, frame_id)
    return jsonify(frame.get(points_key, []) if frame else [])


def _save_points(frame_id, points_key):
    """Generic handler for saving points to frame metadata."""
    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "Invalid JSON data"}), 400
    
    points = data.get("points", [])
    metadata = load_metadata()
    frame = find_frame(metadata, frame_id)
    if not frame:
        return jsonify({"error": "Frame not found"}), 404

    frame[points_key] = points
    save_metadata(metadata)
    return jsonify({"success": True})


@app.route("/api/frame/<frame_id>/lane-points", methods=["GET"])
def api_get_lane_points(frame_id):
    """Get lane points for frame."""
    return _get_points(frame_id, "lane_points")


@app.route("/api/frame/<frame_id>/lane-points", methods=["POST"])
def api_save_lane_points(frame_id):
    """Save lane points for frame."""
    return _save_points(frame_id, "lane_points")


# ============================================================================
# Routes - Drivability
# ============================================================================

@app.route("/api/drivability/colors")
def api_drivability_colors():
    return jsonify(list_drivability_colors())


@app.route("/api/frame/<frame_id>/drivability-flood-fill", methods=["POST"])
def api_drivability_flood_fill(frame_id):
    """Flood fill from point on drivability image."""
    return _handle_mask_request(
        frame_id,
        "drivability",
        flood_fill_region,
        only_above=False,
        prefer_processed=True
    )


@app.route("/api/frame/<frame_id>/analyze-unlabeled-instances", methods=["GET"])
def api_analyze_unlabeled_instances(frame_id):
    img_data = load_image_data(frame_id, "instance_camera", prefer_processed=False)
    if not img_data:
        return jsonify({"error": "Instance image not found"}), 404

    # Load drivability image to check surrounding colors
    drivability_data = load_image_data(frame_id, "drivability", prefer_processed=True)
    if not drivability_data:
        drivability_data = load_image_data(frame_id, "drivability", prefer_processed=False)
    
    drivability_img = decode_image(drivability_data["data"]) if drivability_data else None

    img = decode_image(img_data["data"])
    h, w = img.shape[:2]
    
    # R channel contains semantic ID, G+B channels contain instance ID
    r_channel = img[:, :, 2]  # BGR format, so R is index 2
    
    # Find pixels where semantic ID is unlabeled
    unlabeled_mask = np.isin(r_channel, [0, 21, 22, 23, 26])
    
    if not np.any(unlabeled_mask):
        return jsonify({"unlabeled_instances": [], "auto_assigned_instances": []})
    
    # Extract unique instance colors in unlabeled regions
    unlabeled_pixels = img[unlabeled_mask]
    unique_colors = np.unique(unlabeled_pixels.reshape(-1, 3), axis=0)
    
    # Build list of unlabeled instances
    unlabeled_instances = []
    auto_assigned_instances = []
    
    for color in unique_colors:
        # Create mask for this specific instance
        mask = np.all(img == color, axis=-1)
        count = int(np.sum(mask))
        
        # Get instance ID from G and B channels
        instance_id = int(color[1]) + int(color[0]) * 256  # G + B*256
        
        # Get semantic ID from R channel
        semantic_id = int(color[2])
        
        # Find a representative point (center of mass)
        y_coords, x_coords = np.where(mask)
        if len(y_coords) == 0:
            continue
            
        rep_y = int(np.mean(y_coords))
        rep_x = int(np.mean(x_coords))
        
        # For small instances (<=20 pixels), auto-assign based on surrounding area
        if count <= 20 and drivability_img is not None:
            # Create circular mask with radius 10 around representative point
            radius = 10
            y_min = max(0, rep_y - radius)
            y_max = min(h, rep_y + radius + 1)
            x_min = max(0, rep_x - radius)
            x_max = min(w, rep_x + radius + 1)
            
            # Get surrounding region from drivability image
            surrounding = drivability_img[y_min:y_max, x_min:x_max]
            
            # Create circular mask
            yy, xx = np.ogrid[y_min:y_max, x_min:x_max]
            circle_mask = (yy - rep_y)**2 + (xx - rep_x)**2 <= radius**2
            
            if np.any(circle_mask):
                # Get colors in the circular region
                surrounding_colors = surrounding[circle_mask[:surrounding.shape[0], :surrounding.shape[1]]]
                
                # Find most common color
                unique_surr_colors, counts = np.unique(
                    surrounding_colors.reshape(-1, 3), axis=0, return_counts=True
                )
                most_common_idx = np.argmax(counts)
                most_common_color = unique_surr_colors[most_common_idx]
                
                # Find which drivability group this color belongs to (using closest match)
                color_type_index = 0
                min_distance = float('inf')
                for group_num in sorted(DRIVABILITY_GROUPS.keys()):
                    group_color = np.array(DRIVABILITY_GROUPS[group_num]["color"])
                    distance = np.sum((most_common_color - group_color) ** 2)
                    if distance < min_distance:
                        min_distance = distance
                        color_type_index = group_num - 1
                
                # Create the mask for this instance
                instance_mask = mask.astype(np.uint8) * 255
                
                auto_assigned_instances.append({
                    "instance_id": instance_id,
                    "semantic_id": semantic_id,
                    "color": color.tolist(),
                    "count": count,
                    "representative_point": {"x": rep_x, "y": rep_y},
                    "mask": encode_image(instance_mask),
                    "assigned_color_type": color_type_index
                })
            else:
                # Fallback: add to unlabeled if can't analyze surroundings
                unlabeled_instances.append({
                    "instance_id": instance_id,
                    "semantic_id": semantic_id,
                    "color": color.tolist(),
                    "count": count,
                    "representative_point": {"x": rep_x, "y": rep_y}
                })
        else:
            # Add larger instances to unlabeled list
            unlabeled_instances.append({
                "instance_id": instance_id,
                "semantic_id": semantic_id,
                "color": color.tolist(),
                "count": count,
                "representative_point": {"x": rep_x, "y": rep_y}
            })
    
    # Sort by pixel count (largest first)
    unlabeled_instances.sort(key=lambda x: x["count"], reverse=True)
    
    return jsonify({
        "unlabeled_instances": unlabeled_instances,
        "auto_assigned_instances": auto_assigned_instances
    })


@app.route("/api/frame/<frame_id>/drivability-instance-mask", methods=["POST"])
def api_drivability_instance_mask(frame_id):
    """Create mask for instance at point on instance segmentation image."""
    return _handle_mask_request(
        frame_id,
        "instance_camera",
        create_instance_mask,
        prefer_processed=True
    )


@app.route("/api/frame/<frame_id>/apply-drivability-edits", methods=["POST"])
def api_apply_drivability_edits(frame_id):
    """Apply colored masks to drivability image."""
    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "Invalid JSON data"}), 400

    masks_with_colors = data.get("masksWithColors", [])

    try:
        # Load base and current images
        base_path = image_path(frame_id, "drivability", processed=False)
        base_img = read_image(base_path) if base_path.exists() else None
        if base_img is None:
            return jsonify({"error": "Base drivability image not found"}), 404

        current_path = image_path(frame_id, "drivability", processed=True)
        current_img = read_image(current_path) if current_path.exists() else base_img.copy()

        # Apply masks and save
        updated = apply_colored_masks(current_img, masks_with_colors)
        cv2.imwrite(str(current_path), updated)
        
        return jsonify({"success": True, "drivability": encode_image(updated)})
    except Exception as exc:
        return jsonify({"error": f"Failed to apply drivability edits: {str(exc)}"}), 500


@app.route("/api/frame/<frame_id>/drivability-points", methods=["GET"])
def api_get_drivability_points(frame_id):
    """Get drivability points for frame."""
    return _get_points(frame_id, "drivability_points")


@app.route("/api/frame/<frame_id>/drivability-points", methods=["POST"])
def api_save_drivability_points(frame_id):
    """Save drivability points for frame."""
    return _save_points(frame_id, "drivability_points")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Hand-check the frames of one town")
    parser.add_argument("--town", default="Town05", help="Reads camera_output_<town>/ (default: Town05)")
    CAMERA_OUTPUT = Path(__file__).parent / f"camera_output_{parser.parse_args().town}"
    META_FILE = CAMERA_OUTPUT / "meta.json"
    app.run(debug=True, port=5000)