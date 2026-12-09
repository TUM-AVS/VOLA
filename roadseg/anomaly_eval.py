"""AnomalyTrack loading + per-rank STRICT metrics, usable during training.

The COCO category NAME is the vulnerability rank ('1'=obstacles,
'3'=vehicles, '4'=biologicals). STRICT follows eval_anomaly_qwen.py /
mmseg2: a pixel is correct ONLY if driv == 0 AND vuln == annotated rank.
Here driv == 0 is the NON-drivable rank (rank 6 = "current"/most-drivable),
so predicting driv == 0 on an anomaly pixel is the correct hit.
"""
from __future__ import annotations

import json
import os.path as osp
from collections import defaultdict

import numpy as np
import torch
from PIL import Image, ImageDraw

ANOMALY_RANKS = (1, 3, 4)


def normalize_roboflow_name(name: str) -> str:
    """Strip the roboflow export suffix: stem_jpg.rf.<hash>.jpg -> stem.jpg."""
    for ext in ("jpg", "jpeg", "png"):
        marker = f"_{ext}.rf."
        if marker in name:
            return name.split(marker)[0] + f".{ext}"
    return name


def rle_decode(counts_str: str, h: int, w: int) -> np.ndarray:
    """Decode COCO compressed RLE (pycocotools string format) to (h, w) bool.

    Runs alternate background/foreground in COLUMN-major order; values past
    the second are deltas against the count two positions back.
    """
    counts: list[int] = []
    i = 0
    n = len(counts_str)
    while i < n:
        x = 0
        k = 0
        more = True
        while more:
            c = ord(counts_str[i]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            i += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    flat = np.zeros(h * w, dtype=bool)
    pos = 0
    val = False
    for cnt in counts:
        flat[pos : pos + cnt] = val
        pos += cnt
        val = not val
    return flat.reshape((w, h)).T


def load_anomaly_images(root: str, limit: int) -> list[dict]:
    """Merged per-image vuln-rank target (-1 = unlabeled); RLE + polygon."""
    with open(osp.join(root, "_annotations.coco.json"), "r", encoding="utf-8") as fh:
        coco = json.load(fh)
    cat_rank = {}
    for c in coco["categories"]:
        try:
            cat_rank[c["id"]] = int(c["name"])
        except ValueError:
            continue
    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    out = []
    for im in coco["images"]:
        anns = anns_by_img.get(im["id"])
        if not anns:
            continue
        h, w = im["height"], im["width"]
        target = np.full((h, w), -1, dtype=np.int16)
        for a in anns:
            r = cat_rank.get(a["category_id"])
            if r is None:
                continue
            seg = a.get("segmentation")
            if isinstance(seg, dict) and "counts" in seg:
                sh, sw = seg.get("size", (h, w))
                counts = seg["counts"]
                if isinstance(counts, bytes):
                    counts = counts.decode("ascii")
                target[rle_decode(counts, int(sh), int(sw))] = r
            elif isinstance(seg, list):
                canvas = Image.new("L", (w, h), 0)
                draw = ImageDraw.Draw(canvas)
                for poly in seg:
                    if len(poly) >= 6:
                        draw.polygon([tuple(poly[i : i + 2]) for i in range(0, len(poly), 2)], fill=1)
                target[np.array(canvas, dtype=bool)] = r
        out.append({"name": normalize_roboflow_name(im["file_name"]), "h": h, "w": w, "target": target})
        if limit and len(out) >= limit:
            break
    return out


def strict_counts(pred_driv: np.ndarray, pred_vuln: np.ndarray, target: np.ndarray) -> dict:
    """Per-rank STRICT hit/total counts for one image (accumulate across images).

    Returns {"rank{r}": (hits, n), "annotated": n_ann, "joint_hits": h,
    "driv0_hits": h0} with hits = (driv==0 AND vuln==r) on annotated-rank-r px.
    """
    ann = target >= 0
    out: dict = {"annotated": int(ann.sum()), "joint_hits": 0, "driv0_hits": int(((pred_driv == 0) & ann).sum())}
    for r in ANOMALY_RANKS:
        m = target == r
        n = int(m.sum())
        if n == 0:
            continue
        hits = int(((pred_driv == 0) & (pred_vuln == r) & m).sum())
        out[f"rank{r}"] = (hits, n)
        out["joint_hits"] += hits
    return out


def anatomy_counts(pred_driv: np.ndarray, pred_vuln: np.ndarray, target: np.ndarray) -> dict:
    """Per-image failure anatomy (accumulate across images, finalize in
    evaluate_anomaly_per_rank): per-gt-rank leak histogram of predicted vuln
    ranks, and summed |pred_vuln - target| ordinal error + valid pixel count.

    Ported from commit 6d084aa (component_anomaly_anatomy). The size-bucket and
    bio-gate-confidence pieces are NOT ported: they need per-instance COCO area
    and the raw vuln logits, neither of which is available from these 3 arrays.

    GT ranks in AnomalyTrack are always one of ANOMALY_RANKS=(1,3,4); predicted
    vuln ranks span [0, max_rank] (rank_predict on the K=5 vuln axis), so
    bincount(minlength=max_rank+1) covers them without truncation.
    """
    out: dict = {}
    valid = target >= 0            # match strict_counts' validity convention (target == -1 is unlabeled)
    max_rank = max(ANOMALY_RANKS)
    for r in ANOMALY_RANKS:
        sel = valid & (target == r)
        if sel.any():
            preds = pred_vuln[sel]
            out[f"leak_{r}"] = np.bincount(preds, minlength=max_rank + 1).tolist()
    err = np.abs(pred_vuln.astype(np.int64) - target.astype(np.int64))[valid]
    out["ord_err_sum"] = int(err.sum())
    out["ord_err_n"] = int(valid.sum())
    return out


def object_counts(pred_driv: np.ndarray, pred_vuln: np.ndarray, target: np.ndarray) -> dict:
    """Per-rank PER-OBJECT scores (accumulate across images, average over objects).

    Each GT object (connected component of one rank) gets a STRICT-correct pixel
    fraction (driv==0 AND vuln==rank) and a majority-recognition flag (mode of
    the predicted vuln over the object == rank). Returns ``{rank{r}: (sum_frac,
    sum_recall, n_obj)}`` so the caller can average over OBJECTS -- each animal
    counts once regardless of size, unlike the pixel-weighted ``strict_counts``
    (where one giant close-up animal dominates the rank).
    """
    from scipy.ndimage import label

    out: dict = {}
    strict_ok = pred_driv == 0
    nv = max(ANOMALY_RANKS) + 1
    for r in ANOMALY_RANKS:
        m = target == r
        if not m.any():
            continue
        lab, ncc = label(m)
        sum_frac = 0.0
        sum_recall = 0
        for k in range(1, ncc + 1):
            sel = lab == k
            sum_frac += float((strict_ok[sel] & (pred_vuln[sel] == r)).mean())
            maj = int(np.bincount(pred_vuln[sel].astype(np.int64), minlength=nv).argmax())
            if maj == r:
                sum_recall += 1
        out[f"rank{r}"] = (sum_frac, sum_recall, ncc)
    return out


def evaluate_anomaly_per_rank(
    model, tokenizer, decoder, anomaly_root: str, schema, *,
    limit: int = 0,
) -> dict[str, float]:
    """Per-rank STRICT metrics over the annotated AnomalyTrack images.

    Eval-mode full forward per image; predictions nearest-resized to the
    original resolution so numbers are comparable with eval_anomaly_qwen.py.
    Restores train() mode on model/decoder before returning (mirrors
    evaluate_llm_as_repr).
    """
    from roadseg.decoder_utils import identify_image_token_positions
    from roadseg.messages import build_llm_routed_message
    from roadseg.modeling import (
        forward_vlm_with_features_and_logits,
        prepare_model_inputs,
        resolve_model_runtime_device,
        resolve_spatial_merge_size,
    )
    from roadseg.rank_heads import rank_predict

    device = resolve_model_runtime_device(model)
    model.eval()
    decoder.eval()
    images = load_anomaly_images(anomaly_root, limit)
    totals: dict = defaultdict(int)
    rank_tot: dict[int, list[int]] = {r: [0, 0] for r in ANOMALY_RANKS}
    max_rank = max(ANOMALY_RANKS)
    leak_tot: dict[int, list[int]] = {r: [0] * (max_rank + 1) for r in ANOMALY_RANKS}
    ord_err_sum = 0
    ord_err_n = 0
    obj_tot: dict[int, list] = {r: [0.0, 0, 0] for r in ANOMALY_RANKS}  # [sum_frac, sum_recall, n_obj]
    n_imgs = 0
    merge = resolve_spatial_merge_size(model)
    image_token_id = int(
        getattr(tokenizer, "image_token_id", None) or tokenizer.convert_tokens_to_ids("<|image_pad|>")
    )
    head_type = getattr(decoder, "head_type", "corn")
    with torch.no_grad():
        for im in images:
            path = osp.join(anomaly_root, "images", im["name"])
            if not osp.isfile(path):
                continue
            pil = Image.open(path).convert("RGB")
            inputs = prepare_model_inputs(
                tokenizer, build_llm_routed_message(pil, schema), device
            )
            _v, last_hidden, _ = forward_vlm_with_features_and_logits(
                model, inputs, no_grad=True,
            )
            pos = identify_image_token_positions(
                input_ids=inputs["input_ids"].detach().cpu(),
                image_grid_thw=inputs["image_grid_thw"].detach().cpu(),
                image_token_id=image_token_id,
                spatial_merge_size=merge,
            )
            out = decoder(
                last_hidden=last_hidden,
                image_grid_thw=inputs["image_grid_thw"],
                image_token_positions=pos,
                image=torch.from_numpy(np.array(pil)).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device),
                spatial_merge_size=merge,
            )
            preds = {}
            for axis_idx, key in ((0, "driv"), (1, "vuln")):
                rmap = rank_predict(out["axis_logits"][axis_idx], head_type)[0]
                rmap = rmap.to(torch.uint8).cpu().numpy()
                preds[key] = np.array(
                    Image.fromarray(rmap).resize((im["w"], im["h"]), Image.NEAREST), dtype=np.uint8
                )
            c = strict_counts(preds["driv"], preds["vuln"], im["target"])
            totals["annotated"] += c["annotated"]
            totals["joint_hits"] += c["joint_hits"]
            totals["driv0_hits"] += c["driv0_hits"]
            for r in ANOMALY_RANKS:
                if f"rank{r}" in c:
                    rank_tot[r][0] += c[f"rank{r}"][0]
                    rank_tot[r][1] += c[f"rank{r}"][1]
            a = anatomy_counts(preds["driv"], preds["vuln"], im["target"])
            for r in ANOMALY_RANKS:
                row = a.get(f"leak_{r}")
                if row is not None:
                    for j, v in enumerate(row):
                        leak_tot[r][j] += v
            ord_err_sum += a["ord_err_sum"]
            ord_err_n += a["ord_err_n"]
            oc = object_counts(preds["driv"], preds["vuln"], im["target"])
            for r in ANOMALY_RANKS:
                if f"rank{r}" in oc:
                    sf, srec, nobj = oc[f"rank{r}"]
                    obj_tot[r][0] += sf
                    obj_tot[r][1] += srec
                    obj_tot[r][2] += nobj
            n_imgs += 1
    model.train()
    decoder.train()
    metrics: dict[str, float] = {"anomaly/images": float(n_imgs)}
    if totals["annotated"]:
        metrics["anomaly/strict_joint"] = totals["joint_hits"] / totals["annotated"]
        metrics["anomaly/driv0_rate"] = totals["driv0_hits"] / totals["annotated"]
    for r in ANOMALY_RANKS:
        hits, n = rank_tot[r]
        if n:
            metrics[f"anomaly/strict_rank{r}"] = hits / n
    metrics["anomaly/anatomy/ord_err"] = ord_err_sum / max(1, ord_err_n)
    for r in ANOMALY_RANKS:
        row_sum = sum(leak_tot[r])
        if row_sum:
            for j, v in enumerate(leak_tot[r]):
                metrics[f"anomaly/anatomy/leak_{r}_to{j}"] = v / row_sum
    # PER-OBJECT metrics: average each object's score over ALL objects (size-unbiased)
    tot_frac, tot_nobj = 0.0, 0
    for r in ANOMALY_RANKS:
        sf, srec, nobj = obj_tot[r]
        if nobj:
            metrics[f"anomaly/obj/strict_rank{r}"] = sf / nobj
            metrics[f"anomaly/obj/recall_rank{r}"] = srec / nobj
            tot_frac += sf
            tot_nobj += nobj
    if tot_nobj:
        metrics["anomaly/obj/strict_mean"] = tot_frac / tot_nobj
        metrics["anomaly/obj/n_objects"] = float(tot_nobj)
    return metrics
