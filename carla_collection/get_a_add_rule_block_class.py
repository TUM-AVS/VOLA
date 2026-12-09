#!/usr/bin/env python3
"""Analyze drivability pairs and apply A/A1/A2 -> A3 transition rules."""

from pathlib import Path
import argparse
from typing import Tuple

import cv2
import numpy as np
import matplotlib.pyplot as plt


def _get_reachability_colors():
	"""Match main.py reachability colors exactly (BGR tuples)."""
	cmap = plt.get_cmap("RdYlGn_r")

	a_rgba = cmap(0.0 / 6.0)
	b_rgba = cmap(1.0 / 6.0)

	a = (int(a_rgba[2] * 255), int(a_rgba[1] * 255), int(a_rgba[0] * 255))

	a1_rgba = tuple(a_rgba[i] * 0.75 + b_rgba[i] * 0.25 for i in range(3))
	a2_rgba = tuple(a_rgba[i] * 0.50 + b_rgba[i] * 0.50 for i in range(3))
	a3_rgba = tuple(a_rgba[i] * 0.25 + b_rgba[i] * 0.75 for i in range(3))

	a1 = (int(a1_rgba[2] * 255), int(a1_rgba[1] * 255), int(a1_rgba[0] * 255))
	a2 = (int(a2_rgba[2] * 255), int(a2_rgba[1] * 255), int(a2_rgba[0] * 255))
	a3 = (int(a3_rgba[2] * 255), int(a3_rgba[1] * 255), int(a3_rgba[0] * 255))

	return a, a1, a2, a3


def _eq_color(img: np.ndarray, color_bgr: Tuple[int, int, int]) -> np.ndarray:
	"""Return a boolean mask where pixels equal the target BGR color."""
	color = np.array(color_bgr, dtype=np.uint8)
	return np.all(img == color, axis=-1)


def find_candidate_pairs(drivability_dir: Path, min_pixels: int):
	"""Find image pairs where pixels transition from A/A1/A2 to A3."""
	a, a1, a2, a3 = _get_reachability_colors()

	transitions = []
	originals = sorted(
		p for p in drivability_dir.glob("*.png") if not p.name.endswith("_processed.png")
	)

	for orig_path in originals:
		proc_path = orig_path.with_name(f"{orig_path.stem}_processed.png")
		if not proc_path.exists():
			continue

		orig = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
		proc = cv2.imread(str(proc_path), cv2.IMREAD_COLOR)
		if orig is None or proc is None or orig.shape != proc.shape:
			continue

		from_dark = _eq_color(orig, a) | _eq_color(orig, a1) | _eq_color(orig, a2)
		to_light = _eq_color(proc, a3)
		changed_mask = from_dark & to_light
		changed_count = int(np.count_nonzero(changed_mask))

		if changed_count > min_pixels:
			transitions.append((orig_path, proc_path, changed_mask, changed_count))

	transitions.sort(key=lambda x: x[3], reverse=True)
	return transitions


def save_visualization(selected, output_path: Path):
	"""Save a figure with original, processed, and highlighted transition masks."""
	rows = len(selected)
	fig, axes = plt.subplots(rows, 3, figsize=(16, 4 * rows))

	if rows == 1:
		axes = np.array([axes])

	for r, (orig_path, proc_path, changed_mask, changed_count) in enumerate(selected):
		orig = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
		proc = cv2.imread(str(proc_path), cv2.IMREAD_COLOR)

		overlay = orig.copy()
		# Blue overlay to spotlight A/A1/A2 -> A3 transition pixels.
		overlay[changed_mask] = (255, 0, 0)

		axes[r, 0].imshow(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
		axes[r, 0].set_title(f"Original: {orig_path.name}")
		axes[r, 0].axis("off")

		axes[r, 1].imshow(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB))
		axes[r, 1].set_title(f"Processed: {proc_path.name}")
		axes[r, 1].axis("off")

		axes[r, 2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
		axes[r, 2].set_title(f"A/A1/A2 -> A3 pixels: {changed_count}")
		axes[r, 2].axis("off")

	fig.tight_layout()
	output_path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(output_path, dpi=150)
	plt.close(fig)


def _iter_pair_paths(drivability_dir: Path):
	"""Yield (orig_path, processed_path) for valid unprocessed/processed pairs."""
	originals = sorted(
		p
		for p in drivability_dir.glob("*.png")
		if not p.name.endswith("_processed.png") and not p.name.endswith("_processed_rule.png")
	)
	for orig_path in originals:
		proc_path = orig_path.with_name(f"{orig_path.stem}_processed.png")
		if proc_path.exists():
			yield orig_path, proc_path


def apply_rule_and_save(drivability_dir: Path, replacement_color=(128, 128, 128)):
	"""Create *_processed_rule.png where A/A1/A2 -> A3 transitions are recolored."""
	a, a1, a2, a3 = _get_reachability_colors()
	processed_pairs = 0
	saved_images = 0
	changed_pixels_total = 0

	for orig_path, proc_path in _iter_pair_paths(drivability_dir):
		orig = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
		proc = cv2.imread(str(proc_path), cv2.IMREAD_COLOR)
		if orig is None or proc is None or orig.shape != proc.shape:
			continue

		processed_pairs += 1
		from_dark = _eq_color(orig, a) | _eq_color(orig, a1) | _eq_color(orig, a2)
		to_light = _eq_color(proc, a3)
		changed_mask = from_dark & to_light
		changed_count = int(np.count_nonzero(changed_mask))

		if changed_count <= 0:
			continue

		rule_img = proc.copy()
		rule_img[changed_mask] = np.array(replacement_color, dtype=np.uint8)

		rule_path = proc_path.with_name(proc_path.stem + "_rule.png")
		cv2.imwrite(str(rule_path), rule_img)

		saved_images += 1
		changed_pixels_total += changed_count

	return {
		"processed_pairs": processed_pairs,
		"saved_images": saved_images,
		"changed_pixels_total": changed_pixels_total,
	}


def apply_rule_all_towns(root: Path):
	"""Apply rule generation for Town01, Town02, Town03, Town04, Town05, Town10HD."""
	town_dirs = [
		"camera_output_Town01/drivability",
		"camera_output_Town02/drivability",
		"camera_output_Town03/drivability",
		"camera_output_Town04/drivability",
		"camera_output_Town05/drivability",
		"camera_output_Town10HD/drivability",
	]

	totals = {
		"processed_pairs": 0,
		"saved_images": 0,
		"changed_pixels_total": 0,
	}

	print("Applying rule: A/A1/A2 -> A3 pixels become (128,128,128)")
	for rel_dir in town_dirs:
		dir_path = root / rel_dir
		if not dir_path.exists():
			print(f"[SKIP] Missing directory: {dir_path}")
			continue

		stats = apply_rule_and_save(dir_path)
		print(
			f"[DONE] {dir_path}: "
			f"pairs={stats['processed_pairs']}, "
			f"saved={stats['saved_images']}, "
			f"changed_pixels={stats['changed_pixels_total']}"
		)

		for k in totals:
			totals[k] += stats[k]

	print(
		"TOTAL: "
		f"pairs={totals['processed_pairs']}, "
		f"saved={totals['saved_images']}, "
		f"changed_pixels={totals['changed_pixels_total']}"
	)


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument(
		"--mode",
		type=str,
		default="rule-all",
		choices=["visualize", "rule-all", "rule-one-dir"],
		help="Operation mode",
	)
	parser.add_argument(
		"--root",
		type=Path,
		default=Path("."),
		help="Workspace root path used by --mode rule-all",
	)
	parser.add_argument(
		"--dir",
		type=Path,
		default=Path("camera_output_Town01/drivability"),
		help="Directory containing drivability images for visualize/rule-one-dir",
	)
	parser.add_argument(
		"--min-pixels",
		type=int,
		default=50,
		help="Minimum A/A1/A2 -> A3 changed pixels to keep a pair",
	)
	parser.add_argument(
		"--num-show",
		type=int,
		default=5,
		help="Number of qualifying pairs to visualize",
	)
	parser.add_argument(
		"--out",
		type=Path,
		default=Path("test_output/Town01/a_to_a3_examples.png"),
		help="Output visualization image path",
	)
	args = parser.parse_args()

	print("Reachability colors (BGR):")
	a, a1, a2, a3 = _get_reachability_colors()
	print(f"A={a}, A1={a1}, A2={a2}, A3={a3}")

	if args.mode == "rule-all":
		apply_rule_all_towns(args.root)
		return

	if not args.dir.exists():
		raise FileNotFoundError(f"Directory not found: {args.dir}")

	if args.mode == "rule-one-dir":
		stats = apply_rule_and_save(args.dir)
		print(
			f"[DONE] {args.dir}: "
			f"pairs={stats['processed_pairs']}, "
			f"saved={stats['saved_images']}, "
			f"changed_pixels={stats['changed_pixels_total']}"
		)
		return

	candidates = find_candidate_pairs(args.dir, args.min_pixels)
	if not candidates:
		print("No pairs found with transitions above threshold.")
		return

	selected = candidates[: args.num_show]
	save_visualization(selected, args.out)

	print(f"Found {len(candidates)} pairs with > {args.min_pixels} changed pixels.")
	print(f"Saved {len(selected)} visualized pairs to: {args.out}")
	print("Selected pairs:")
	for orig_path, proc_path, _, count in selected:
		print(f"- {orig_path.name} <-> {proc_path.name}: {count} pixels")


if __name__ == "__main__":
	main()
