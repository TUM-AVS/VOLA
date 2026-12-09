# VOLA: Improving Open-World Driving by VLM-Based Semantic Attribute Prediction

## Layout

```text
train.py                    # training entry point; a no-arg run reproduces the reference run
roadseg/                    # core training library
├── attributes.py           # discover the attribute schema from the dataset folders
├── data.py                 # load per-attribute rank masks, apply augmentation
├── messages.py             # build the per-attribute VLM prompt
├── modeling.py             # load the VLM, build the decoder
├── llm_as_repr.py          # decode over a single VLM hidden layer
├── rank_heads.py           # per-pixel rank heads + their loss and decode
├── pointrend_refiner.py    # PointRend boundary refinement
├── training.py             # training loop with in-loop validation
├── evaluation.py           # per-attribute validation metrics
├── checkpoints.py          # checkpoint save / load (carries the schema)
├── config.py               # dataclass configs and defaults
└── train_class_freq.json   # per-rank base rates for the nominal head bias
carla_collection/           # build the CARLA dataset from the simulator (steps in its README)
├── start_collection.sh     # start CARLA, then collect every town
├── main.py                 # drive the ego car, save synchronized frames + automatic labels
├── camera_processor.py     # decode sensor images, map semantic tags to label colors
├── lane_utils.py           # find the lanes around the ego car and paint them by reachability
├── projection.py           # world / camera / pixel coordinate transforms
├── helpers/                # background traffic and changing weather
├── app.py                  # web app to crop frames and fix lane labels (static/, templates/)
├── get_a_add_rule_block_class.py  # add the red-light (rule_block) class
├── get_processed_data.py   # export the checked frames of one town
├── a_dataset_arr.py        # split the towns into train / val / test
├── b_2label.py             # color labels to class index 0-10
└── c_attribute_masks.py    # class index to the driv / vul rank masks train.py reads
```

## Train

The defaults reproduce the reference run, so a bare command trains it:

```bash
python train.py
```

Point it at your data or change any hyperparameter with CLI flags:

```bash
python train.py \
  --attributes-root carla/attributes \
  --train-img-dir carla/images/train --val-img-dir carla/images/val \
  --epochs 12
```

`python train.py --help` lists every option. Weights & Biases logging is off by
default; pass `--wandb` to enable it.
