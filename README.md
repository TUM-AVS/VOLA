# VOLA: Improving Open-World Driving by VLM-Based Semantic Attribute Prediction

## Abstract

Driving in the real world is open-world: a car may encounter a fallen mattress, a deer, or other objects outside its training data.
Naming them is not enough.
The system must know how to treat each region: can it drive over it, how severe would a collision be?
We therefore shift scene perception from category labels to dense action-relevant attributes, where each pixel is labeled by how it should affect motion rather than by object name.

We instantiate this general formulation with two ordered attributes: 7-rank drivability and 5-rank vulnerability.
We read Qwen3.5 image-token hidden states directly as a spatial semantic representation.
A lightweight boundary-aware decoder then turns this coarse token grid into sharp full-resolution attribute maps.
The whole process requires *neither* autoregressive text generation *nor* an external mask model such as SAM.

We train on dense attribute labels built in CARLA and test transfer to real scenes and to novel obstacles never seen in training.
We compare with vision-only segmenters trained on the same attributes and prompted VLM segmenters.
Our model matches strong vision-only segmenters on familiar categories and improves transfer to real open-world anomalies, reaching 69.4% mean vulnerability-rank recall versus 57.1% for the best vision-only baseline and 53.9% for the best prompted VLM baseline.

These results show that VLM image tokens provide useful semantic cues for transferring driving attributes to objects outside the training vocabulary.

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

## Checkpoints

The checkpoints are hosted on [Hugging Face](https://huggingface.co/TUM-AVS/VOLA).

| Model or experiment | Download |
| --- | --- |
| VOLA main model | [checkpoints](https://huggingface.co/TUM-AVS/VOLA/tree/main/00_main_model) |
| Tapped layer ablations | [checkpoints](https://huggingface.co/TUM-AVS/VOLA/tree/main/01_ablation_tap_layer) |
| PointRend ablations | [checkpoints](https://huggingface.co/TUM-AVS/VOLA/tree/main/02_ablation_pointrend) |
| Loss ablations | [checkpoints](https://huggingface.co/TUM-AVS/VOLA/tree/main/03_ablation_loss) |
