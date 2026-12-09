# CARLA data collection

This folder builds the training data that `train.py` reads: RGB images in
`carla/images/<split>/` and one rank mask per attribute in
`carla/attributes/{driv,vul}/<split>/`.

## Requirements

- CARLA 0.9.15
- Python 3.7 with `numpy opencv-python matplotlib pillow tqdm flask`

Run every command from inside this folder.

## Pipeline

**1. Collect frames.** Starts CARLA, then drives an autopilot car through
Town01, Town02, Town03, Town04, Town05 and Town10HD:

```bash
CARLA_ROOT=/abs/path/to/CARLA_0.9.15 ./start_collection.sh
```

Each town goes to `camera_output_<Town>/`. Every saved frame has an RGB,
depth, semantic and instance image, plus an automatic color label in
`drivability/`. Settings sit at the top of `main.py`: 1200 frames per town,
one frame every 2 s of simulated time, 1280x720, FOV 90, 100 vehicles and
100 walkers. We changed the traffic between towns for our dataset.

**2. Check frames by hand.** A small web app (open http://localhost:5000):

```bash
python app.py --town Town01
```

For each frame: crop, then fix lane colors with a flood fill. This writes
`*_processed.png`. A lane pixel that the automatic label calls current,
reachable or not-reachable, and that you recolor to opposite, becomes
`rule_block` in step 3.

**3. Add the red-light class.** Writes `*_processed_rule.png` for every town:

```bash
python get_a_add_rule_block_class.py
```

**4. Export each town.** Repeat for every town:

```bash
python get_processed_data.py --town Town01
```

**5. Split by town.** Train = Town02-05, val = Town01, test = Town10HD:

```bash
python a_dataset_arr.py --out ../carla
```

**6. Colors to class index (0-10).** Overwrites the annotations in place:

```bash
python b_2label.py --annotations ../carla/annotations
```

**7. Class index to attribute ranks.** Writes `../carla/attributes/driv/`
(rank 0-6) and `../carla/attributes/vul/` (rank 0-4):

```bash
python c_attribute_masks.py --carla-root ../carla
```

`../carla` is where `train.py` looks by default.
