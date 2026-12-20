"""Evaluate a checkpoint on the held-out test legs (Dice and HD95 in mm, at model resolution).

Usage:  python -m knee.evaluate --ckpt runs/swin_v1/best.pt [--subset test]
"""
import argparse
import csv
import json

import numpy as np
import torch
from monai.metrics import compute_dice, compute_hausdorff_distance
from monai.networks.utils import one_hot

from .config import BONES, NUM_CLASSES
from .inference import KneeReconstructor, keep_largest_components
from .io import normalize_hu
from .preprocess import OUT_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--subset", default="test", choices=["train", "val", "test"])
    args = ap.parse_args()

    rec = KneeReconstructor(args.ckpt)
    ids = json.loads((OUT_DIR / "dataset.json").read_text())["split"][args.subset]
    rows = []
    for cid in ids:
        img = np.load(OUT_DIR / f"{cid}_img.npy")
        gt = np.load(OUT_DIR / f"{cid}_lbl.npy")
        pred = keep_largest_components(rec.predict_probs(normalize_hu(img)).argmax(0).astype(np.uint8))
        p = one_hot(torch.from_numpy(pred)[None, None].long(), NUM_CLASSES)
        g = one_hot(torch.from_numpy(gt)[None, None].long(), NUM_CLASSES)
        dice = compute_dice(p, g, include_background=False)[0].numpy()
        hd95 = compute_hausdorff_distance(p, g, include_background=False, percentile=95,
                                          spacing=rec.spacing)[0].numpy()
        rows.append([cid, *dice, *hd95])
        print(f"{cid:10s} " + "  ".join(f"{b}: dice {d:.3f} hd95 {h:5.1f}mm"
                                       for b, d, h in zip(BONES, dice, hd95)), flush=True)

    arr = np.array([r[1:] for r in rows], dtype=float)
    mean = np.nanmean(arr, 0)
    print("\nMEAN       " + "  ".join(f"{b}: dice {mean[i]:.3f} hd95 {mean[i + len(BONES)]:5.1f}mm"
                                    for i, b in enumerate(BONES)))
    out = args.ckpt.replace(".pt", f"_{args.subset}_metrics.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case"] + [f"dice_{b}" for b in BONES] + [f"hd95_{b}" for b in BONES])
        w.writerows(rows + [["MEAN", *mean]])
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
