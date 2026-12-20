"""Train a ViT-based segmentation model on the preprocessed knee CTs.

Usage:  python -m knee.train --name swin_v1 [--arch swinunetr|unetr] [--epochs 300]
        python -m knee.train --name swin_v1 --resume      # continue from last.pt
"""
import argparse
import csv
import json
import math
import time

import numpy as np
import torch
from monai.data import CacheDataset, ThreadDataLoader, decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.transforms import (AsDiscrete, ClassesToIndicesd, Compose, CropForegroundd,
                              EnsureChannelFirstd, EnsureTyped, LoadImaged, RandAffined,
                              RandCropByLabelClassesd, RandFlipd, RandScaleIntensityd,
                              RandShiftIntensityd, ScaleIntensityRanged, SpatialPadd)
from monai.utils import set_determinism
from torch.utils.tensorboard import SummaryWriter

from .config import BONES, HU_MAX, HU_MIN, NUM_CLASSES, ROI_SIZE, RUNS_DIR, TARGET_SPACING
from .model import build_model
from .preprocess import OUT_DIR


def body_mask(x):
    return x > 0.15  # roughly > -200 HU after scaling: skip air around the leg


def get_transforms(roi, device):
    base = [
        LoadImaged(["image", "label"], reader="NumpyReader", image_only=True),
        EnsureChannelFirstd(["image", "label"], channel_dim="no_channel"),
        ScaleIntensityRanged("image", HU_MIN, HU_MAX, 0.0, 1.0, clip=True),
        CropForegroundd(["image", "label"], source_key="image", select_fn=body_mask, margin=8,
                        allow_smaller=True),
        SpatialPadd(["image", "label"], roi),
        EnsureTyped("label", dtype=torch.uint8),
    ]
    train = Compose(base + [
        ClassesToIndicesd("label", num_classes=NUM_CLASSES, image_key="image", image_threshold=0.15,
                          max_samples_per_class=50_000),
        RandCropByLabelClassesd(["image", "label"], "label", roi, ratios=[1, 1, 1, 1, 2],
                                num_classes=NUM_CLASSES, num_samples=2, indices_key="label_cls_indices"),
        EnsureTyped(["image", "label"], device=device, dtype=torch.float32, track_meta=False),
        RandFlipd(["image", "label"], prob=0.5, spatial_axis=0),  # left <-> right leg
        RandAffined(["image", "label"], prob=0.3, rotate_range=[0.26] * 3, scale_range=[0.1] * 3,
                    mode=("bilinear", "nearest"), padding_mode="border"),
        RandScaleIntensityd("image", factors=0.1, prob=0.5),
        RandShiftIntensityd("image", offsets=0.05, prob=0.5),
    ])
    val = Compose(base + [EnsureTyped(["image", "label"], device=device, track_meta=False)])
    return train, val


def files_for(ids):
    return [{"image": str(OUT_DIR / f"{i}_img.npy"), "label": str(OUT_DIR / f"{i}_lbl.npy"), "id": i}
            for i in ids]


def validate(model, loader, roi, device):
    model.eval()
    metric = DiceMetric(include_background=False, reduction="mean_batch")
    post_pred, post_lbl = AsDiscrete(argmax=True, to_onehot=NUM_CLASSES), AsDiscrete(to_onehot=NUM_CLASSES)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for batch in loader:
            logits = sliding_window_inference(batch["image"], roi, 4, model, overlap=0.25, mode="gaussian")
            preds = [post_pred(p) for p in decollate_batch(logits.float())]
            labels = [post_lbl(l) for l in decollate_batch(batch["label"].float())]
            metric(preds, labels)
    per_class = metric.aggregate().cpu().numpy()
    metric.reset()
    return per_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default="swinunetr", choices=["swinunetr", "unetr"])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--feature-size", type=int, default=48)
    ap.add_argument("--no-checkpointing", action="store_true", help="faster but needs more VRAM")
    ap.add_argument("--max-cases", type=int, default=0, help="debug: limit number of cases")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    set_determinism(0)
    device = torch.device("cuda")
    run_dir = RUNS_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    roi = ROI_SIZE

    split = json.loads((OUT_DIR / "dataset.json").read_text())["split"]
    train_ids, val_ids = split["train"], split["val"]
    if args.max_cases:
        train_ids, val_ids = train_ids[:args.max_cases], val_ids[:1]
    print(f"train {len(train_ids)} legs, val {len(val_ids)} legs")

    train_tf, val_tf = get_transforms(roi, device)
    train_ds = CacheDataset(files_for(train_ids), train_tf, cache_rate=1.0, num_workers=4)
    val_ds = CacheDataset(files_for(val_ids), val_tf, cache_rate=1.0, num_workers=4)
    train_loader = ThreadDataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
    val_loader = ThreadDataLoader(val_ds, batch_size=1, num_workers=0)

    model = build_model(args.arch, roi, args.feature_size, not args.no_checkpointing).to(device)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    warmup = 5

    def lr_lambda(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (epoch - warmup) / max(1, args.epochs - warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler()
    config = {"arch": args.arch, "roi_size": list(roi), "feature_size": args.feature_size,
              "spacing": list(TARGET_SPACING), "bones": BONES, "hu_range": [HU_MIN, HU_MAX]}

    start_epoch, best = 0, -1.0
    if args.resume and (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        print(f"Resumed at epoch {start_epoch}, best dice {best:.4f}")

    writer = SummaryWriter(run_dir / "tb")
    log_path = run_dir / "log.csv"
    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "loss", "lr", "val_mean_dice"] + [f"dice_{b}" for b in BONES])

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, losses = time.time(), []
        for batch in train_loader:
            x, y = batch["image"], batch["label"]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()
        mean_loss, lr = float(np.mean(losses)), opt.param_groups[0]["lr"]
        writer.add_scalar("train/loss", mean_loss, epoch)
        writer.add_scalar("train/lr", lr, epoch)
        msg = f"epoch {epoch + 1}/{args.epochs}  loss {mean_loss:.4f}  lr {lr:.2e}  {time.time() - t0:.0f}s"

        row = [epoch + 1, mean_loss, lr, ""] + [""] * len(BONES)
        if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
            per_class = validate(model, val_loader, roi, device)
            mean_dice = float(per_class.mean())
            for b, d in zip(BONES, per_class):
                writer.add_scalar(f"val/dice_{b}", d, epoch)
            writer.add_scalar("val/mean_dice", mean_dice, epoch)
            row = [epoch + 1, mean_loss, lr, mean_dice] + per_class.tolist()
            msg += "  val dice " + " ".join(f"{b}={d:.3f}" for b, d in zip(BONES, per_class))
            if mean_dice > best:
                best = mean_dice
                torch.save({"model": model.state_dict(), "config": config, "epoch": epoch,
                            "val_dice": per_class.tolist()}, run_dir / "best.pt")
                msg += "  *best*"
        print(msg, flush=True)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "config": config},
                   run_dir / "last.pt")

    print(f"Finished. Best val mean dice {best:.4f}. Checkpoint: {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
