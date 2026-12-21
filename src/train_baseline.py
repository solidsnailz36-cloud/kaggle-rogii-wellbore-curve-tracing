#!/usr/bin/env python3
"""Train a zone-masked ResNet34 U-Net baseline on b01 crops."""
from __future__ import annotations

import argparse
import csv
import os
import random
import time
import json

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

os.environ["HF_HOME"] = "./workspace/work/hf_cache"
os.environ["TORCH_HOME"] = "./workspace/work/torch_cache"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from segmentation_models_pytorch import Unet
from torch.utils.data import DataLoader, Dataset

SEED = 42
CROPS = Path("./workspace/work/crops_b01")
EXP = Path("./workspace/work/exp001_unet_r34")
BATCH_SIZE = 16
EPOCHS = 12
WORKERS = 4
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class CropDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, augment: bool):
        self.rows = rows.reset_index(drop=True)
        self.transform = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.35),
                A.RandomGamma(p=0.25),
                A.GaussNoise(std_range=(0.01, 0.06), p=0.15),
                A.GaussianBlur(blur_limit=(3, 3), p=0.08),
            ],
            additional_targets={"curve_mask": "mask", "zone_mask": "mask"},
            seed=SEED,
        ) if augment else None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows.iloc[index]
        with Image.open(CROPS / row.image) as image:
            rgb = np.asarray(image.convert("RGB"))
        with Image.open(CROPS / row.curve_mask) as image:
            curve = np.asarray(image.convert("L"))
        with Image.open(CROPS / row.zone_mask) as image:
            zone = np.asarray(image.convert("L"))
        if self.transform is not None:
            transformed = self.transform(image=rgb, curve_mask=curve, zone_mask=zone)
            rgb = transformed["image"]
            curve = transformed["curve_mask"]
            zone = transformed["zone_mask"]
        rgb = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        rgb = (rgb - mean) / std
        curve = np.ascontiguousarray(curve > 0, dtype=np.float32)[None, ...]
        zone = np.ascontiguousarray(zone > 0, dtype=np.float32)[None, ...]
        return torch.from_numpy(rgb), torch.from_numpy(curve), torch.from_numpy(zone)


def masked_loss(logits: torch.Tensor, target: torch.Tensor, zone: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    target = target.float()
    probabilities = torch.sigmoid(logits)
    valid = zone > 0.5
    valid_float = valid.to(dtype=logits.dtype)
    valid_count = valid_float.sum(dim=(1, 2, 3)).clamp_min(1.0)
    bce_per_pixel = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    masked_bce = (bce_per_pixel * valid_float).sum(dim=(1, 2, 3)) / valid_count
    masked_prob = probabilities * valid_float
    masked_target = target * valid_float
    intersection = (masked_prob * masked_target).sum(dim=(1, 2, 3))
    denominator = masked_prob.sum(dim=(1, 2, 3)) + masked_target.sum(dim=(1, 2, 3))
    dice = (2.0 * intersection + 1.0) / (denominator + 1.0)
    return (0.5 * masked_bce + 0.5 * (1.0 - dice)).mean()


def validation_metrics(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float, float]:
    model.eval()
    losses, intersection, pred_total, true_total = [], 0.0, 0.0, 0.0
    with torch.inference_mode():
        for image, target, zone in loader:
            image, target, zone = image.to(device, non_blocking=True), target.to(device, non_blocking=True), zone.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(image)
                loss = masked_loss(logits, target, zone)
            losses.append(float(loss.item()))
            prediction = (torch.sigmoid(logits.float()) >= 0.5) & (zone > 0.5)
            truth = (target > 0.5) & (zone > 0.5)
            intersection += float((prediction & truth).sum().item())
            pred_total += float(prediction.sum().item())
            true_total += float(truth.sum().item())
    dice = (2 * intersection + 1.0) / (pred_total + true_total + 1.0)
    iou = (intersection + 1.0) / (pred_total + true_total - intersection + 1.0)
    return float(np.mean(losses)) if losses else float("nan"), dice, iou


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, best_dice: float, history: list[dict]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "seed": SEED,
        "epoch": epoch,
        "best_dice": best_dice,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "history": history,
        "model_config": {"encoder_name": "resnet34", "encoder_weights": "imagenet", "in_channels": 3, "classes": 1},
    }, temp)
    temp.replace(path)


def seed_worker(worker_id: int) -> None:
    worker_seed = SEED + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    worker = torch.utils.data.get_worker_info()
    if worker.dataset.transform is not None:
        worker.dataset.transform.set_random_seed(worker_seed)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    if os.uname().nodename != "gongweilinux":
        raise SystemExit("refusing to train outside gongweilinux")
    if os.system("mountpoint -q ./workspace") != 0:
        raise SystemExit("./workspace is not mounted")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.set_num_threads(4)
    seed_everything(SEED)
    EXP.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(CROPS / "crops_index.csv", dtype={"id": str})
    well_ids = sorted(index["id"].unique().tolist())
    if len(well_ids) != 500:
        raise RuntimeError(f"expected 500 b01 wells in the crop index, found {len(well_ids)}")
    rng = random.Random(SEED)
    validation_ids = set(rng.sample(well_ids, max(1, round(len(well_ids) * 0.1))))
    train_rows = index[~index["id"].isin(validation_ids)].reset_index(drop=True)
    validation_rows = index[index["id"].isin(validation_ids)].reset_index(drop=True)
    train_dataset = CropDataset(train_rows, augment=True)
    validation_dataset = CropDataset(validation_rows, augment=False)
    (EXP / "split.json").write_text(json.dumps({"seed": SEED, "train_ids": sorted(set(train_rows["id"])), "validation_ids": sorted(validation_ids)}, indent=2) + "\n")
    (EXP / "environment.txt").write_text(f"torch={torch.__version__} cuda={torch.version.cuda}\n")
    worker_options = {"multiprocessing_context": "spawn", "worker_init_fn": seed_worker} if args.workers else {}
    loader_generator = torch.Generator().manual_seed(SEED)
    accumulation_steps = max(1, 16 // args.batch_size)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0, drop_last=False, generator=loader_generator, **worker_options)
    validation_loader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0, **worker_options)

    torch.hub.set_dir("./workspace/work/torch_cache")
    device = torch.device("cuda")
    model = Unet(encoder_name="resnet34", encoder_weights="imagenet", in_channels=3, classes=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_dice = -1.0
    best_epoch = 0
    history: list[dict] = []
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        model.train()
        train_losses = []
        optimizer.zero_grad(set_to_none=True)
        for batch_index, (image, target, zone) in enumerate(train_loader):
            image, target, zone = image.to(device, non_blocking=True), target.to(device, non_blocking=True), zone.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(image)
                loss = masked_loss(logits, target, zone)
            group_size = min(accumulation_steps, len(train_loader) - (batch_index // accumulation_steps) * accumulation_steps)
            (loss / group_size).backward()
            should_step = (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == len(train_loader)
            if should_step:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            train_losses.append(float(loss.detach().item()))
            if (batch_index + 1) % 100 == 0:
                print(f"epoch={epoch} batch={batch_index + 1}/{len(train_loader)} loss={train_losses[-1]:.5f}", flush=True)
        val_loss, val_dice, val_iou = validation_metrics(model, validation_loader, device)
        scheduler.step()
        elapsed = time.perf_counter() - started
        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        if val_dice >= best_dice:
            best_dice = val_dice
            best_epoch = epoch
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_masked_dice": val_dice,
            "val_masked_iou": val_iou,
            "seconds": elapsed,
            "peak_vram_gib": torch.cuda.max_memory_allocated(device) / (1024 ** 3),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        pd.DataFrame(history).to_csv(EXP / "history.csv", index=False)
        print("epoch " + " ".join(f"{key}={value:.6f}" if isinstance(value, float) else f"{key}={value}" for key, value in record.items()), flush=True)
        save_checkpoint(EXP / "last.pt", model, optimizer, scheduler, epoch, best_dice, history)
        if epoch == best_epoch:
            save_checkpoint(EXP / "best.pt", model, optimizer, scheduler, epoch, best_dice, history)
    summary = {
        "seed": SEED,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_val_masked_dice": best_dice,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": accumulation_steps,
        "effective_batch_size": args.batch_size * accumulation_steps,
        "workers": args.workers,
        "train_wells": len(set(train_rows["id"])),
        "validation_wells": len(validation_ids),
        "train_crops": len(train_rows),
        "validation_crops": len(validation_rows),
        "peak_vram_gib": max(item["peak_vram_gib"] for item in history),
    }
    (EXP / "run_summary.json").write_text(__import__("json").dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("run summary:", summary, flush=True)
    return 0


if __name__ == "__main__":
    Image.MAX_IMAGE_PIXELS = None
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    raise SystemExit(main())
