#!/usr/bin/env python3
"""Train the b01-b11 multi-batch 768 px U-Net experiment."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HOME'] = './workspace/work/hf_cache'
os.environ['TORCH_HOME'] = './workspace/work/torch_cache'
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import albumentations as A
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from segmentation_models_pytorch import Unet
from torch.utils.data import DataLoader, Dataset

SEED = 42
RAW = Path('./workspace/data')
CROPS = Path('./workspace/work/crops_b01_b11')
EXP = Path('./workspace/work/exp002_multibatch')
BATCHES = tuple(f'b{number:02d}' for number in range(1, 12))
EPOCHS = 15
BATCH_SIZE = 2
EFFECTIVE_BATCH_SIZE = 16
WORKERS = 6
csv.field_size_limit(sys.maxsize)
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


class CropDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, augment: bool):
        self.rows = rows.reset_index(drop=True)
        self.transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.35),
            A.RandomGamma(p=0.25),
            A.GaussNoise(std_range=(0.01, 0.05), p=0.15),
            A.GaussianBlur(blur_limit=(3, 3), p=0.08),
        ], additional_targets={'curve_mask': 'mask', 'zone_mask': 'mask'}, seed=SEED) if augment else None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows.iloc[index]
        with Image.open(CROPS / row.image) as source:
            rgb = np.asarray(source.convert('RGB'))
        with Image.open(CROPS / row.curve_mask) as source:
            curve = np.asarray(source.convert('L'))
        with Image.open(CROPS / row.zone_mask) as source:
            zone = np.asarray(source.convert('L'))
        if self.transform is not None:
            result = self.transform(image=rgb, curve_mask=curve, zone_mask=zone)
            rgb, curve, zone = result['image'], result['curve_mask'], result['zone_mask']
        rgb = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        rgb = np.ascontiguousarray((rgb - mean) / std)
        curve = np.ascontiguousarray((curve > 0).astype(np.float32)[None, ...])
        zone = np.ascontiguousarray((zone > 0).astype(np.float32)[None, ...])
        return torch.from_numpy(rgb), torch.from_numpy(curve), torch.from_numpy(zone)


def masked_loss(logits: torch.Tensor, target: torch.Tensor, zone: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    target = target.float()
    valid = (zone > 0.5).to(logits.dtype)
    valid_count = valid.sum(dim=(1, 2, 3)).clamp_min(1.0)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    masked_bce = (bce * valid).sum(dim=(1, 2, 3)) / valid_count
    probabilities = torch.sigmoid(logits) * valid
    masked_target = target * valid
    intersection = (probabilities * masked_target).sum(dim=(1, 2, 3))
    denominator = probabilities.sum(dim=(1, 2, 3)) + masked_target.sum(dim=(1, 2, 3))
    dice_loss = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
    return (0.6 * masked_bce + 0.4 * dice_loss).mean()


def validation_metrics(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    losses, intersection, predicted, actual = [], 0, 0, 0
    with torch.inference_mode():
        for image, target, zone in loader:
            image = image.to(device, non_blocking=True, memory_format=torch.channels_last)
            target = target.to(device, non_blocking=True)
            zone = zone.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits = model(image)
                loss = masked_loss(logits, target, zone)
            losses.append(float(loss.item()))
            prediction = (torch.sigmoid(logits.float()) >= 0.5) & (zone > 0.5)
            truth = (target > 0.5) & (zone > 0.5)
            intersection += int((prediction & truth).sum().item())
            predicted += int(prediction.sum().item())
            actual += int(truth.sum().item())
    dice = (2 * intersection + 1.0) / (predicted + actual + 1.0)
    iou = (intersection + 1.0) / (predicted + actual - intersection + 1.0)
    return float(np.mean(losses)), dice, iou


def atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, best_dice: float, history: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save({
        'seed': SEED,
        'epoch': epoch,
        'best_dice': best_dice,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'history': history,
        'model_config': {'architecture': 'smp.Unet', 'encoder_name': 'tu-convnext_small',
                         'encoder_weights': True, 'in_channels': 3, 'classes': 1},
    }, temporary)
    temporary.replace(path)


def worker_init(worker_id: int) -> None:
    seed = SEED + worker_id
    random.seed(seed)
    np.random.seed(seed)
    worker = torch.utils.data.get_worker_info()
    if worker and worker.dataset.transform is not None:
        worker.dataset.transform.set_random_seed(seed)


def allowed_wells() -> set[tuple[str, str]]:
    result = set()
    for part in BATCHES:
        path = RAW / f'train_curves_{part}.csv'
        with path.open(newline='', encoding='utf-8') as handle:
            result.update((part, row['id']) for row in csv.DictReader(handle))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--effective-batch-size', type=int, default=EFFECTIVE_BATCH_SIZE)
    parser.add_argument('--workers', type=int, default=WORKERS)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.effective_batch_size < args.batch_size or args.workers < 0:
        parser.error('invalid epochs, batch size, effective batch size, or worker count')
    if os.uname().nodename != 'gongweilinux' or subprocess.run(['mountpoint', '-q', './workspace']).returncode:
        raise SystemExit('requires gongweilinux with ./workspace mounted')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit('CUDA with BF16 support is required')
    torch.set_num_threads(4)
    seed_everything(SEED)
    EXP.mkdir(parents=True, exist_ok=True)
    index_path = CROPS / 'crops_index.csv'
    index = pd.read_csv(index_path, dtype={'id': str, 'part': str})
    required_columns = {'part', 'id', 'crop_index', 'kind', 'image', 'curve_mask', 'zone_mask'}
    if not required_columns.issubset(index.columns):
        raise RuntimeError(f'crop index is missing columns: {sorted(required_columns - set(index.columns))}')
    indexed_wells = set(zip(index['part'], index['id']))
    allowed = allowed_wells()
    if not indexed_wells or not indexed_wells.issubset(allowed) or not set(index['part']).issubset(BATCHES):
        raise RuntimeError('crop index contains wells outside the b01-b11 source CSVs')
    if index.duplicated(['part', 'id', 'crop_index']).any():
        raise RuntimeError('crop index contains duplicate crop entries')
    crop_counts = index.groupby(['part', 'id']).size()
    if not bool((crop_counts == 6).all()):
        raise RuntimeError('each indexed b01-b11 well must contain exactly six crops')
    expected_crop_count = len(allowed) * 6
    if len(index) != expected_crop_count:
        raise RuntimeError(f'expected {expected_crop_count} b01-b11 crops, found {len(index)}')
    well_ids = sorted(indexed_wells)
    rng = random.Random(SEED)
    validation_wells = set(rng.sample(well_ids, max(1, round(len(well_ids) * 0.05))))
    train_wells = set(well_ids) - validation_wells
    train_rows = index[[key not in validation_wells for key in zip(index['part'], index['id'])]].reset_index(drop=True)
    validation_rows = index[[key in validation_wells for key in zip(index['part'], index['id'])]].reset_index(drop=True)
    split = {
        'seed': SEED,
        'split_unit': 'well',
        'train_fraction': 0.95,
        'validation_fraction': 0.05,
        'source_batches': list(BATCHES),
        'train_wells': [f'{part}/{well_id}' for part, well_id in sorted(train_wells)],
        'validation_wells': [f'{part}/{well_id}' for part, well_id in sorted(validation_wells)],
    }
    split_path = EXP / 'split.json'
    if split_path.exists():
        saved = json.loads(split_path.read_text(encoding='utf-8'))
        if saved.get('train_wells') != split['train_wells'] or saved.get('validation_wells') != split['validation_wells']:
            raise RuntimeError('saved split.json does not match the current deterministic split')
    else:
        atomic_json(split_path, split)
    if set(split['train_wells']) & set(split['validation_wells']):
        raise RuntimeError('well leakage between train and validation splits')
    for field in ('image', 'curve_mask', 'zone_mask'):
        missing = [value for value in index[field] if not (CROPS / value).is_file()]
        if missing:
            raise RuntimeError(f'missing indexed crop files, first examples: {missing[:5]}')
    train_data = CropDataset(train_rows, augment=True)
    validation_data = CropDataset(validation_rows, augment=False)
    options = {'worker_init_fn': worker_init} if args.workers else {}
    train_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              pin_memory=True, persistent_workers=args.workers > 0, drop_last=False,
                              generator=train_generator, **options)
    validation_loader = DataLoader(validation_data, batch_size=args.batch_size, shuffle=False,
                                   num_workers=args.workers, pin_memory=True,
                                   persistent_workers=args.workers > 0, **options)
    accumulation_steps = max(1, args.effective_batch_size // args.batch_size)
    device = torch.device('cuda')
    model = Unet(encoder_name='tu-convnext_small', encoder_weights=True, in_channels=3, classes=1)
    model = model.to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    start_epoch, best_dice, best_epoch = 1, -1.0, 0
    history: list[dict] = []
    checkpoint = EXP / 'last.pt'
    if args.resume:
        if not checkpoint.exists():
            raise SystemExit('--resume requested but last.pt does not exist')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        start_epoch = int(saved['epoch']) + 1
        best_dice = float(saved['best_dice'])
        history = list(saved['history'])
        best_epoch = max(history, key=lambda item: item['val_masked_dice'])['epoch'] if history else 0
        train_generator.set_state(saved.get('loader_generator_state', train_generator.get_state()))
        print(f'resuming at epoch {start_epoch}', flush=True)
    model_config = {'architecture': 'smp.Unet', 'encoder_name': 'tu-convnext_small',
                    'encoder_weights': True, 'input_size': [768, 768], 'precision': 'bfloat16'}
    atomic_json(EXP / 'environment.json', {'torch': torch.__version__, 'cuda': torch.version.cuda,
                                           'gpu': torch.cuda.get_device_name(device), 'bf16': True,
                                           'model': model_config, 'batches': list(BATCHES)})
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        model.train()
        train_losses = []
        optimizer.zero_grad(set_to_none=True)
        for batch_number, (image, target, zone) in enumerate(train_loader, start=1):
            image = image.to(device, non_blocking=True, memory_format=torch.channels_last)
            target = target.to(device, non_blocking=True)
            zone = zone.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits = model(image)
                loss = masked_loss(logits, target, zone)
            group_start = ((batch_number - 1) // accumulation_steps) * accumulation_steps
            group_size = min(accumulation_steps, len(train_loader) - group_start)
            (loss / group_size).backward()
            if batch_number % accumulation_steps == 0 or batch_number == len(train_loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            train_losses.append(float(loss.detach().item()))
            if batch_number % 2000 == 0:
                print(f'epoch={epoch} batch={batch_number}/{len(train_loader)} loss={train_losses[-1]:.5f}', flush=True)
        val_loss, val_dice, val_iou = validation_metrics(model, validation_loader, device)
        scheduler.step()
        elapsed = time.perf_counter() - started
        best_epoch = epoch if val_dice >= best_dice else best_epoch
        best_dice = max(best_dice, val_dice)
        record = {
            'epoch': epoch,
            'train_loss': float(np.mean(train_losses)),
            'val_loss': val_loss,
            'val_masked_dice': val_dice,
            'val_masked_iou': val_iou,
            'seconds': elapsed,
            'peak_vram_gib': torch.cuda.max_memory_allocated(device) / 1024 ** 3,
            'learning_rate': optimizer.param_groups[0]['lr'],
        }
        history.append(record)
        pd.DataFrame(history).to_csv(EXP / 'history.csv', index=False)
        print('epoch ' + ' '.join(f'{key}={value:.6f}' if isinstance(value, float) else f'{key}={value}'
                                  for key, value in record.items()), flush=True)
        checkpoint_payload = {
            'seed': SEED,
            'epoch': epoch,
            'best_dice': best_dice,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'history': history,
            'loader_generator_state': train_generator.get_state(),
            'model_config': model_config,
            'batches': list(BATCHES),
        }
        temporary = checkpoint.with_suffix('.pt.tmp')
        torch.save(checkpoint_payload, temporary)
        temporary.replace(checkpoint)
        if epoch == best_epoch:
            best_path = EXP / 'best.pt'
            best_temp = best_path.with_suffix('.pt.tmp')
            torch.save(checkpoint_payload, best_temp)
            best_temp.replace(best_path)
    summary = {
        'seed': SEED,
        'epochs_requested': args.epochs,
        'epochs_completed': len(history),
        'best_epoch': best_epoch,
        'best_val_masked_dice': max((item['val_masked_dice'] for item in history), default=None),
        'best_val_masked_iou': max((item['val_masked_iou'] for item in history), default=None),
        'batch_size': args.batch_size,
        'gradient_accumulation_steps': accumulation_steps,
        'effective_batch_size': args.batch_size * accumulation_steps,
        'workers': args.workers,
        'train_wells': len(train_wells),
        'validation_wells': len(validation_wells),
        'train_crops': len(train_rows),
        'validation_crops': len(validation_rows),
        'peak_vram_gib': max((item['peak_vram_gib'] for item in history), default=0.0),
        'seconds_per_epoch': [item['seconds'] for item in history],
        'source_batches': list(BATCHES),
        'crop_index_parts': sorted(set(index['part'])),
        'b12_read': False,
        'model': model_config,
    }
    atomic_json(EXP / 'run_summary.json', summary)
    print('run summary:', json.dumps(summary), flush=True)
    return 0


if __name__ == '__main__':
    Image.MAX_IMAGE_PIXELS = None
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    raise SystemExit(main())