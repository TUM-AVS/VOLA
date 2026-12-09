import os
import shutil
import random
from pathlib import Path

# Set random seed for reproducibility
random.seed(42)

# Output folder; override with --out
BASE_FOLDER = 'carla'

def create_folder_structure():
    """Create the images and annotations folder structure"""
    folders = [
        f'{BASE_FOLDER}/images/train',
        f'{BASE_FOLDER}/images/val',
        f'{BASE_FOLDER}/images/test',
        f'{BASE_FOLDER}/annotations/train',
        f'{BASE_FOLDER}/annotations/val',
        f'{BASE_FOLDER}/annotations/test'
    ]
    
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
    print("Created folder structure")

def find_town_dirs(prefix):
    """Find town folders that start with the given prefix"""
    return sorted(
        name
        for name in os.listdir(".")
        if os.path.isdir(name) and name.startswith(prefix)
    )

def build_town_entries(prefix, town_key):
    """Build (town_key, town_dir, rgb_folder, attri_folder) entries"""
    town_dirs = find_town_dirs(prefix)
    return [
        (town_key, town_dir, f"{town_key}_rgb", f"{town_key}_attri")
        for town_dir in town_dirs
    ]

def copy_towns_to_split_with_counter(towns, split):
    """Copy files to split using per-town counters to avoid name collisions"""
    counters = {}
    total_images = 0
    total_attri = 0
    missing_attri = 0

    for town_key, town_dir, rgb_folder, attri_folder in towns:
        if town_key not in counters:
            counters[town_key] = 0

        rgb_path = os.path.join(town_dir, rgb_folder)
        attri_path = os.path.join(town_dir, attri_folder)

        attri_by_stem = {}
        if os.path.exists(attri_path):
            for file in sorted(os.listdir(attri_path)):
                src_attri = os.path.join(attri_path, file)
                if os.path.isfile(src_attri):
                    attri_by_stem[Path(file).stem] = file

        if os.path.exists(rgb_path):
            for file in sorted(os.listdir(rgb_path)):
                src_rgb = os.path.join(rgb_path, file)
                if not os.path.isfile(src_rgb):
                    continue

                original_stem = Path(file).stem
                rgb_ext = Path(file).suffix
                new_stem = f"{town_key}_{counters[town_key]:04d}"

                dst_rgb = os.path.join(f'{BASE_FOLDER}/images/{split}', f"{new_stem}{rgb_ext}")
                shutil.copy2(src_rgb, dst_rgb)
                total_images += 1

                attri_file = attri_by_stem.get(original_stem)
                if attri_file:
                    src_attri = os.path.join(attri_path, attri_file)
                    attri_ext = Path(attri_file).suffix
                    dst_attri = os.path.join(f'{BASE_FOLDER}/annotations/{split}', f"{new_stem}{attri_ext}")
                    shutil.copy2(src_attri, dst_attri)
                    total_attri += 1
                else:
                    missing_attri += 1

                counters[town_key] += 1

    return total_images, total_attri, missing_attri

def copy_towns_to_train():
    """Copy 100% of town02, town03, town04, town05 to train with per-town counters"""
    towns = []
    for prefix in ["Town02", "Town03", "Town04", "Town05"]:
        towns.extend(build_town_entries(prefix, prefix.lower()))

    if not towns:
        print("Warning: no train towns found for Town02/Town03/Town04/Town05")

    total_images, total_attri, missing_attri = copy_towns_to_split_with_counter(towns, 'train')
    print(f"Copied {total_images} images and {total_attri} annotations to train")
    if missing_attri > 0:
        print(f"Warning: {missing_attri} train images did not have matching annotations")

def copy_town01_to_val():
    """Copy 100% of Town01* to val with per-town counters"""
    towns = build_town_entries("Town01", "town01")

    if not towns:
        print("Warning: no val towns found for Town01")

    count_rgb, count_attri, missing_attri = copy_towns_to_split_with_counter(towns, 'val')
    print(f"Copied {count_rgb} images and {count_attri} annotations to val")
    if missing_attri > 0:
        print(f"Warning: {missing_attri} val images did not have matching annotations")

def copy_town10hd_to_test():
    """Copy Town10HD* files to test folders with per-town counters"""
    towns = build_town_entries("Town10HD", "town10hd")

    if not towns:
        print("Warning: no test towns found for Town10HD")

    count_rgb, count_attri, missing_attri = copy_towns_to_split_with_counter(towns, 'test')
    print(f"Copied {count_rgb} RGB images and {count_attri} attribute files to test folders")
    if missing_attri > 0:
        print(f"Warning: {missing_attri} test images did not have matching annotations")

def main():
    print("Starting dataset reorganization...")
    print()
    
    # Step 1: Create folder structure
    create_folder_structure()
    
    # Step 2: Copy town02, town03, town05 to train (100%)
    copy_towns_to_train()
    
    # Step 3: Copy town01 to val (100%)
    copy_town01_to_val()
    
    # Step 4: Copy town10HD to test (100%)
    copy_town10hd_to_test()
    
    print()
    print("Dataset reorganization complete!")
    
    # Print summary
    print("\nSummary:")
    print(f"  Train images: {len(os.listdir(f'{BASE_FOLDER}/images/train'))}")
    print(f"  Val images: {len(os.listdir(f'{BASE_FOLDER}/images/val'))}")
    print(f"  Test images: {len(os.listdir(f'{BASE_FOLDER}/images/test'))}")
    print(f"  Train annotations: {len(os.listdir(f'{BASE_FOLDER}/annotations/train'))}")
    print(f"  Val annotations: {len(os.listdir(f'{BASE_FOLDER}/annotations/val'))}")
    print(f"  Test annotations: {len(os.listdir(f'{BASE_FOLDER}/annotations/test'))}")
    print(f"\nAll data organized in: {BASE_FOLDER}/")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Split the exported towns into train / val / test")
    parser.add_argument("--out", default=BASE_FOLDER, help=f"Output folder (default: {BASE_FOLDER})")
    BASE_FOLDER = parser.parse_args().out
    main()
