import os
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm



# Define class map with index starting from 0
CLASS_MAP = {
    0: {
        'name': 'current',
        'rgb': (0, 104, 55),
        'description': 'The ego vehicle current lane and directly forward-connected lanes.'
    },
    1: {
        'name': 'reachable',
        'rgb': (18, 121, 64),
        'description': 'Lanes in the same direction that are reachable via permitted lane changes, and the lanes they lead to.'
    },
    2: {
        'name': 'not_reachable',
        'rgb': (37, 139, 73),
        'description': 'Lanes in the same direction that are not reachable via lane changes, and the lanes they lead to'
    },
    3: {
        'name': 'opposite',
        'rgb': (56, 157, 82),
        'description': 'Lanes in the opposite direction of travel.'
    },
    4: {
        'name': 'rule_block',
        'rgb': (128,128,128),
        'description': 'blocked by the red light.'
    },
    5: {
        'name': 'off_road',
        'rgb': (75, 175, 92),
        'description': 'Emergency off-road zones.'
    },
    6: {
        'name': 'obstacles',
        'rgb': (183, 224, 117),
        'description': 'Physical obstacles and road-associated structures with moderate collision consequences.'
    },
    7: {
        'name': 'walls',
        'rgb': (254, 254, 189),
        'description': 'Walls and solid architecture with high-impact risk and visual occlusion. '
    },
    8: {
        'name': 'vehicles',
        'rgb': (253, 190, 111),
        'description': 'Protected vehicle agents'
    },
    9: {
        'name': 'pedestrians',
        'rgb': (233, 87, 57),
        'description': 'Vulnerable human agents'
    },
    10: {
        'name': 'non_drivable',
        'rgb': (165, 0, 38),
        'description': 'Semantically non-drivable areas like the sky'
    }
}

# Additional color mappings (colors that should map to existing classes)
ADDITIONAL_COLOR_MAPPINGS = {
    (0, 0, 0): 6,  # Black -> obstacles (class 6)
}

UNKNOWN_LABEL = 255




def create_rgb_to_label_map():
    """Create a mapping from RGB tuples to class labels."""
    rgb_to_label = {}
    for label, info in CLASS_MAP.items():
        rgb_to_label[info['rgb']] = label
    
    # Add additional color mappings
    rgb_to_label.update(ADDITIONAL_COLOR_MAPPINGS)
    
    return rgb_to_label


def create_packed_rgb_lut(rgb_to_label):
    """Create a 24-bit RGB lookup table for fast vectorized conversion."""
    # 24-bit color space (256^3). uint8 keeps memory usage around 16 MB.
    lut = np.full(256 ** 3, UNKNOWN_LABEL, dtype=np.uint8)
    for (r, g, b), label in rgb_to_label.items():
        lut[(r << 16) | (g << 8) | b] = np.uint8(label)
    return lut


def pack_rgb_array(img_array):
    """Pack RGB channels into a single uint32 value: 0xRRGGBB."""
    return (
        (img_array[:, :, 0].astype(np.uint32) << 16)
        | (img_array[:, :, 1].astype(np.uint32) << 8)
        | img_array[:, :, 2].astype(np.uint32)
    )


def convert_rgb_to_label_map(image_path, packed_lut, delete_original=True):
    """
    Convert an RGB annotation image to a single-channel label map.
    
    Args:
        image_path: Path to the RGB annotation image
        packed_lut: 24-bit RGB lookup table mapping packed RGB to class labels
        delete_original: Whether to delete the original image after conversion
        
    Returns:
        List of unmapped RGB values if any were found
    """
    # Load image
    img = Image.open(image_path)
    img_array = np.asarray(img, dtype=np.uint8)
    
    # Handle both RGB and RGBA images
    if img_array.ndim == 2:
        # Already grayscale, skip
        return []
    
    if img_array.shape[2] == 4:
        # RGBA - take only RGB channels
        img_array = img_array[:, :, :3]
    
    packed = pack_rgb_array(img_array)
    label_map = packed_lut[packed]

    unknown_mask = label_map == UNKNOWN_LABEL
    if np.any(unknown_mask):
        unknown_packed = np.unique(packed[unknown_mask])
        return [
            (int((v >> 16) & 0xFF), int((v >> 8) & 0xFF), int(v & 0xFF))
            for v in unknown_packed
        ]
    
    # Save as single-channel PNG (overwrites original)
    label_img = Image.fromarray(label_map, mode='L')
    label_img.save(image_path)
    
    return []


def process_all_annotations(annotations_dir, delete_original=True):
    """
    Process all annotation images in the directory and subdirectories.
    
    Args:
        annotations_dir: Path to annotations directory
        delete_original: Whether to delete original images after conversion
    """
    rgb_to_label = create_rgb_to_label_map()
    packed_lut = create_packed_rgb_lut(rgb_to_label)
    
    # Find all PNG files
    annotations_path = Path(annotations_dir)
    png_files = list(annotations_path.rglob('*.png'))
    
    print(f"Found {len(png_files)} PNG files to process")
    
    # Track errors
    files_with_errors = {}
    processed_count = 0
    
    # Process each file with progress bar
    for png_file in tqdm(png_files, desc="Converting annotations"):
        unmapped_colors = convert_rgb_to_label_map(str(png_file), packed_lut, delete_original)
        
        if unmapped_colors:
            files_with_errors[str(png_file)] = unmapped_colors
        else:
            processed_count += 1
    
    # Report results
    print(f"\n{'='*80}")
    print(f"Processing complete!")
    print(f"Successfully converted: {processed_count}/{len(png_files)} files")
    
    if files_with_errors:
        print(f"\n{'='*80}")
        print(f"ERROR: {len(files_with_errors)} files contain unmapped RGB values!")
        print(f"{'='*80}")
        
        for file_path, unmapped_colors in files_with_errors.items():
            print(f"\nFile: {file_path}")
            print(f"Unmapped RGB values:")
            for rgb in unmapped_colors:
                print(f"  RGB{rgb}")
        
        raise ValueError(f"Found {len(files_with_errors)} files with unmapped RGB values. See details above.")
    else:
        print(f"All files processed successfully!")
        print(f"{'='*80}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Turn the color annotations into class-index masks, in place")
    parser.add_argument("--annotations", default="carla/annotations", help="Annotations folder (default: carla/annotations)")
    annotations_dir = parser.parse_args().annotations
    
    print("="*80)
    print("RGB to Label Map Conversion")
    print("="*80)
    print("\nClass Map:")
    for idx in sorted(CLASS_MAP.keys()):
        cls = CLASS_MAP[idx]
        print(f"  {idx}: RGB{str(cls['rgb']):20} -> {cls['name']}")
    print("\n" + "="*80)
    
    # Process all annotations
    process_all_annotations(annotations_dir, delete_original=True)
