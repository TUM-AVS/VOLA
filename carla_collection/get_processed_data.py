import json
import os
import shutil
from pathlib import Path

# Default town; override with --town
TOWN_NAME = "Town03"

def create_postprocessed_dataset():
    """
    Create a postprocessed dataset from camera_output folder.
    
    Creates {TOWN_NAME}_post folder structure:
    - {TOWN_NAME}/{town_name}_rgb/ (RGB images)
    - {TOWN_NAME}/{town_name}_attri/ (drivability/attribute images)
    - {TOWN_NAME}/{town_name}.json (filtered metadata)
    """
    
    # Define paths using the global TOWN_NAME variable
    base_dir = Path(__file__).parent
    town_name_lower = TOWN_NAME.lower()
    
    source_dir = base_dir / f"camera_output_{TOWN_NAME}"
    output_dir = base_dir / f"{TOWN_NAME}"
    
    rgb_source_dir = source_dir / "rgb_camera"
    drivability_source_dir = source_dir / "drivability"
    meta_file = source_dir / "meta.json"
    
    rgb_output_dir = output_dir / f"{town_name_lower}_rgb"
    attri_output_dir = output_dir / f"{town_name_lower}_attri"
    json_output_file = output_dir / f"{town_name_lower}.json"
    
    # Create output directories
    print(f"Processing {TOWN_NAME} dataset...")
    print(f"Creating output directories...")
    rgb_output_dir.mkdir(parents=True, exist_ok=True)
    attri_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Read meta.json
    print(f"Reading meta.json...")
    with open(meta_file, 'r') as f:
        meta_data = json.load(f)
    
    print(f"Found {len(meta_data)} entries in meta.json")
    
    # Process each entry
    filtered_data = []
    success_count = 0
    missing_files = []
    
    for entry in meta_data:
        entry_id = entry['id']
        frame_number = entry['frame']
        
        # Source file paths
        rgb_source = rgb_source_dir / f"{entry_id}_processed.png"
        drivability_rule_source = drivability_source_dir / f"{entry_id}_processed_rule.png"
        drivability_processed_source = drivability_source_dir / f"{entry_id}_processed.png"

        # Prefer rule-based drivability output when available.
        if drivability_rule_source.exists():
            drivability_source = drivability_rule_source
        else:
            drivability_source = drivability_processed_source
        
        # Destination file paths
        rgb_dest = rgb_output_dir / f"{entry_id}.png"
        attri_dest = attri_output_dir / f"{entry_id}.png"
        
        # Check if source files exist
        if not rgb_source.exists():
            missing_files.append(f"RGB: {rgb_source}")
            continue
        
        if not drivability_source.exists():
            missing_files.append(f"Drivability: {drivability_source}")
            continue
        
        # Copy and rename files
        try:
            shutil.copy2(rgb_source, rgb_dest)
            shutil.copy2(drivability_source, attri_dest)
            
            # Create filtered metadata entry (keep only: id, map, frame, weather)
            filtered_entry = {
                'id': entry['id'],
                'map': entry['map'],
                'frame': entry['frame'],
                'weather': entry['weather']
            }
            filtered_data.append(filtered_entry)
            
            success_count += 1
            
            if success_count % 100 == 0:
                print(f"Processed {success_count} entries...")
                
        except Exception as e:
            print(f"Error processing {entry_id}: {e}")
            missing_files.append(f"Error with {entry_id}: {e}")
    
    # Save filtered metadata to town03.json
    print(f"Saving filtered metadata to {json_output_file}...")
    with open(json_output_file, 'w') as f:
        json.dump(filtered_data, f, indent=2)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"Processing complete for {TOWN_NAME}!")
    print(f"{'='*60}")
    print(f"Successfully processed: {success_count} entries")
    print(f"Total entries in meta.json: {len(meta_data)}")
    print(f"RGB images copied to: {rgb_output_dir}")
    print(f"Attribute images copied to: {attri_output_dir}")
    print(f"Filtered metadata saved to: {json_output_file}")
    
    if missing_files:
        print(f"\nWarning: {len(missing_files)} files were missing or had errors:")
        for missing in missing_files[:10]:  # Show first 10
            print(f"  - {missing}")
        if len(missing_files) > 10:
            print(f"  ... and {len(missing_files) - 10} more")
    
    print(f"{'='*60}\n")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Gather the hand-checked frames of one town")
    parser.add_argument("--town", default=TOWN_NAME, help=f"Town to export (default: {TOWN_NAME})")
    TOWN_NAME = parser.parse_args().town
    create_postprocessed_dataset()
