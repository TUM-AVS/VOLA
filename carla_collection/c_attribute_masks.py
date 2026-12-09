"""Turn the 11-class masks into one rank mask per attribute.

Reads:  <carla-root>/annotations/{train,val,test}/*.png   (class index 0..10, from b_2label.py)
Writes: <carla-root>/attributes/driv/{train,val,test}/*.png  (rank 0..6)
        <carla-root>/attributes/vul/{train,val,test}/*.png   (rank 0..4)

A higher rank means more drivable (driv) or more vulnerable (vul).
These two folders are what train.py reads (--attributes-root).
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

SPLITS = ("train", "val", "test")

# One row per class index of b_2label.py's CLASS_MAP.
RANK_TABLE = {
    #        cur reach not_r opp rule off obst wall veh ped non_driv
    "driv": [6,  5,    4,    1,  3,   2,  0,   0,   0,  0,  0],
    "vul":  [0,  0,    0,    0,  0,   0,  1,   2,   3,  4,  0],
}
NUM_CLASSES = 11


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--carla-root", type=Path, default=Path("carla"),
                        help="Dataset folder holding annotations/ (default: carla)")
    args = parser.parse_args()

    tables = {name: np.array(ranks, dtype=np.uint8) for name, ranks in RANK_TABLE.items()}
    for split in SPLITS:
        files = sorted((args.carla_root / "annotations" / split).glob("*.png"))
        print(f"[{split}] {len(files)} masks", flush=True)
        for name in tables:
            (args.carla_root / "attributes" / name / split).mkdir(parents=True, exist_ok=True)
        for path in files:
            mask = np.array(Image.open(path), dtype=np.uint8)
            if mask.max() >= NUM_CLASSES:
                raise ValueError(f"{path}: class {mask.max()} is outside 0..{NUM_CLASSES - 1}")
            for name, table in tables.items():
                out = args.carla_root / "attributes" / name / split / path.name
                Image.fromarray(table[mask], mode="L").save(out, optimize=True)
    print("Done.")


if __name__ == "__main__":
    main()
