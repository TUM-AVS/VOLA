"""
Camera image processing utilities for CARLA sensors.
Handles RGB, semantic segmentation, and depth camera data.
"""

import numpy as np
import cv2
import queue
import matplotlib.pyplot as plt

try:
    import carla
except ImportError:
    pass  # Will be imported from main script


# ===== SEMANTIC SEGMENTATION CLASSES =====
# CARLA >= 0.9.15 semantic class definitions (BGR format for OpenCV)
SEMANTIC_CLASSES = {
    0: ("Unlabeled", (0, 0, 0)),
    1: ("Roads", (128, 64, 128)),
    2: ("SideWalks", (232, 35, 244)),
    3: ("Building", (70, 70, 70)),
    4: ("Wall", (156, 102, 102)),
    5: ("Fence", (153, 153, 190)),
    6: ("Pole", (153, 153, 153)),
    7: ("TrafficLight", (30, 170, 250)),
    8: ("TrafficSign", (0, 220, 220)),
    9: ("Vegetation", (35, 142, 107)),
    10: ("Terrain", (152, 251, 152)),
    11: ("Sky", (180, 130, 70)),
    12: ("Pedestrian", (60, 20, 220)),
    13: ("Rider", (0, 0, 255)),
    14: ("Car", (142, 0, 0)),
    15: ("Truck", (70, 0, 0)),
    16: ("Bus", (100, 60, 0)),
    17: ("Train", (100, 80, 0)),
    18: ("Motorcycle", (230, 0, 0)),
    19: ("Bicycle", (32, 11, 119)),
    20: ("Static", (160, 190, 110)),
    21: ("Dynamic", (50, 120, 170)),
    22: ("Other", (80, 90, 55)),
    23: ("Water", (150, 60, 45)),
    24: ("RoadLine", (50, 234, 157)),
    25: ("Ground", (81, 0, 81)),
    26: ("Bridge", (100, 100, 150)),
    27: ("RailTrack", (140, 150, 230)),
    28: ("GuardRail", (180, 165, 180))
}

# Drivability groups (green = drivable -> red = dangerous)
DRIVABILITY_GROUPS = {
    1: {'classes': [1, 24], 'label': 'road'},                     # Road, Roadline
    2: {'classes': [27, 10, 2, 25], 'label': 'off-road'},             # RailTrack, Terrain, Sidewalk, Ground
    3: {'classes': [9, 28, 7, 8, 5, 6, 20, 22, 21], 'label': 'traffic sign/pole'},  # Vegetation, GuardRail, TrafficLight, TrafficSign, Fence, Pole, Static, Others, Dynamic
    4: {'classes': [3, 4, 26], 'label': 'building/wall'},             # Building, Wall, Bridge
    5: {'classes': [14, 15, 16, 17], 'label': 'car/truck'},       # Car, Truck, Bus, Train
    6: {'classes': [12, 13, 18, 19], 'label': 'rider/pedestrian'}, # Pedestrian, Rider, Motorcycle, Bicycle
    7: {'classes': [11, 0, 23], 'label': 'sky'}                          # Sky, Unlabeled, water
}



class CameraSync:
    """Synchronizes multiple camera sensors"""
    def __init__(self):
        self.rgb_image = None
        self.depth_image = None
        self.semantic_image = None
        self.instance_image = None
        self.rgb_queue = queue.Queue()
        self.depth_queue = queue.Queue()
        self.semantic_queue = queue.Queue()
        self.instance_queue = queue.Queue()
        
    def rgb_callback(self, image):
        self.rgb_queue.put(image)
        
    def depth_callback(self, image):
        self.depth_queue.put(image)

    def semantic_callback(self, image):
        self.semantic_queue.put(image)

    def instance_callback(self, image):
        self.instance_queue.put(image)
    
    def clear_queues(self):
        """Clear all queued data to ensure fresh frames"""
        while not self.rgb_queue.empty():
            self.rgb_queue.get()
        while not self.depth_queue.empty():
            self.depth_queue.get()
        while not self.semantic_queue.empty():
            self.semantic_queue.get()
        while not self.instance_queue.empty():
            self.instance_queue.get()
        
    def get_synchronized_data(self, timeout=2.0):
        """Wait for all cameras to have data"""
        try:
            self.rgb_image = self.rgb_queue.get(timeout=timeout)
            self.depth_image = self.depth_queue.get(timeout=timeout)
            self.semantic_image = self.semantic_queue.get(timeout=timeout)
            self.instance_image = self.instance_queue.get(timeout=timeout)
            return True
        except queue.Empty:
            return False


def _assign_drivability_colors():
    """Assign colors from green to red for drivability groups."""
    cmap = plt.get_cmap('RdYlGn_r')  # Green (safe) to Red (dangerous)
    for group_num in DRIVABILITY_GROUPS:
        position = (group_num - 1) / 6.0
        rgba = cmap(position)
        bgr_color = (int(rgba[2] * 255), int(rgba[1] * 255), int(rgba[0] * 255))
        DRIVABILITY_GROUPS[group_num]['color'] = bgr_color

# Assign colors to drivability groups
_assign_drivability_colors()

def process_rgb_image(rgb_image):
    """Convert CARLA RGB image to OpenCV BGR array."""
    array = np.frombuffer(rgb_image.raw_data, dtype=np.uint8)
    array = array.reshape((rgb_image.height, rgb_image.width, 4))
    return array[:, :, :3]  # BGR from BGRA


def process_semantic_image(semantic_image):
    """Process semantic segmentation image.
    
    Returns:
        tag_array: Semantic class IDs (H x W)
        semantic_colored: Colored segmentation with legend (H x W x 3)
        drivability_image: Drivability visualization (H x W x 3)
    """
    # Extract raw image data
    array = np.frombuffer(semantic_image.raw_data, dtype=np.uint8)
    array = array.reshape((semantic_image.height, semantic_image.width, 4))
    tag_array = array[:, :, 2].copy()  # Class IDs from red channel
    
    # Create visualizations
    semantic_colored = create_colored_semantic_image(tag_array)
    semantic_with_legend = add_semantic_legend(semantic_colored)
    drivability_image = create_drivability_image(tag_array)
    
    return tag_array, semantic_with_legend, drivability_image


def create_drivability_image(tag_array):
    """Create drivability color-coded image (green=safe, red=dangerous)."""
    h, w = tag_array.shape
    drivability = np.zeros((h, w, 3), dtype=np.uint8)
    
    for group_info in DRIVABILITY_GROUPS.values():
        mask = np.isin(tag_array, group_info['classes'])
        drivability[mask] = group_info['color']
    
    return drivability


def create_colored_semantic_image(tag_array):
    """Create colored semantic segmentation from class IDs."""
    h, w = tag_array.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)
    
    for class_id, (_, bgr_color) in SEMANTIC_CLASSES.items():
        colored[tag_array == class_id] = bgr_color
    
    return colored


def add_semantic_legend(semantic_image):
    """Add legend beside the image showing semantic class colors."""
    sorted_classes = sorted(SEMANTIC_CLASSES.items())
    
    # Layout configuration
    col_width, row_height = 130, 18
    title_height, padding = 25, 10
    classes_per_col = (len(sorted_classes) + 1) // 2
    legend_w = col_width * 2 + 20
    legend_h = title_height + classes_per_col * row_height + 10
    
    # Create new image with extra width for legend
    img_h, img_w = semantic_image.shape[:2]
    result = np.zeros((img_h, img_w + legend_w, 3), dtype=np.uint8)
    
    # Copy original image to left side
    result[:, :img_w] = semantic_image
    
    # Fill legend area with dark background
    result[:, img_w:] = (40, 40, 40)
    
    # Legend position (in the right panel)
    legend_x = img_w + 10
    legend_y = padding
    
    # Draw border and title
    cv2.rectangle(result, (legend_x, legend_y), 
                  (legend_x + legend_w - 20, legend_y + legend_h), (255, 255, 255), 2)
    cv2.putText(result, "Semantic Classes", (legend_x + 5, legend_y + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    
    # Draw class entries in two columns
    for idx, (class_id, (name, bgr_color)) in enumerate(sorted_classes):
        col = idx // classes_per_col
        row = idx % classes_per_col
        x = legend_x + col * (col_width + 5)
        y = legend_y + title_height + row * row_height
        
        # Color box
        cv2.rectangle(result, (x + 5, y - 10), (x + 18, y + 3), bgr_color, -1)
        cv2.rectangle(result, (x + 5, y - 10), (x + 18, y + 3), (255, 255, 255), 1)
        
        # Label
        cv2.putText(result, name, (x + 22, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
    
    return result


def process_depth_image(depth_image):
    """Decode CARLA depth image to meters.
    
    CARLA encodes depth as 24-bit value across RGB channels.
    Returns depth in meters as float32 array.
    """
    array = np.frombuffer(depth_image.raw_data, dtype=np.uint8)
    array = array.reshape((depth_image.height, depth_image.width, 4))
    
    # Decode 24-bit depth: R + G*256 + B*65536
    r = array[:, :, 2].astype(np.float32)
    g = array[:, :, 1].astype(np.float32)
    b = array[:, :, 0].astype(np.float32)
    
    normalized = (r + g * 256.0 + b * 65536.0) / (256.0**3 - 1.0)
    return normalized * 1000.0  # Convert to meters


def process_instance_image(instance_image):
    """Process instance segmentation image.

    CARLA encodes:
      - semantic class ID in the R channel
      - instance ID in the G and B channels (G + B*256)

    Returns:
        instance_raw: Raw instance image (BGR) with IDs encoded in channels.
    """
    array = np.frombuffer(instance_image.raw_data, dtype=np.uint8)
    array = array.reshape((instance_image.height, instance_image.width, 4))
    return array[:, :, :3].copy()


def get_road_mask(semantic_array):
    """Create binary mask for drivable road surface.
    
    Includes Roads (1) and RoadLines (24).
    Returns binary mask with 255 for road, 0 for non-road.
    """
    return ((semantic_array == 1) | (semantic_array == 24)).astype(np.uint8) * 255
