"""Train a Whisper speaker model variant on the VoxCeleb1 split."""

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
LAB6 = ROOT / "lab6"
for path in (str(ROOT), str(LAB6)):
    if path not in sys.path:
        sys.path.insert(0, path)

from Optimizer import SGDOptimizer
from Scheduler import OneCycleLRScheduler
from coursework.dataset import build_train_val
from coursework.eval import evaluate_model
from coursework.model import VARIANTS, build_model

SAVE_DIR = ROOT / "data" / "coursework_models"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def accuracy(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for audio, labels in loader:
            labels = labels.cuda()
            _loss, prec1 = model(audio, labels)
            correct += prec1.item() * labels.numel()
            total += labels.numel()
    model.train()
    # prec1 is already a percentage (see LossFunction.accuracy).
    return correct / max(total, 1)


def train_one_epoch(model, loader, optimizer, scheduler, epoch, log_every=0):
    model.train()
    started = time.time()
    loss_sum = 0.0
    acc_sum = 0.0
    steps = 0
    for audio, labels in loader:
        labels = labels.cuda()
        optimizer.zero_grad()
        loss, prec1 = model(audio, labels)
        loss.backward()
        optimizer.step()
        scheduler[0].step()
        loss_sum += loss.item()
        acc_sum += prec1.item()
        steps += 1
        if log_every and steps % log_every == 0:
            minutes = (time.time() - started) / 60
            print(
                f"Epoch {epoch}, step {steps}/{len(loader)}, Loss {loss_sum / steps:.4f},"
                f" Accuracy (train set) {acc_sum / steps:.3f}%, {minutes:.1f} min",
                flush=True,
            )
    return loss_sum / steps, acc_sum / steps


def save_checkpoint(model, optimizer, scheduler, epoch, path, **info):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler[0].state_dict(),
            "epoch": epoch,
            **info,
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=["time_pool", *VARIANTS], default="time_pool")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-interval", type=int, default=5)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--log-every", type=int, default=0, help="print the running training loss every N steps")
    args = parser.parse_args()

    set_seed(args.seed)
    train_set, val_set, n_classes = build_train_val(args.max_frames, args.max_frames, augment=True)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=False,
    )
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = build_model(n_classes, variant=args.variant, freeze_feats=False).cuda()
    optimizer = SGDOptimizer(model.parameters(), lr=args.lr, weight_decay=0)
    scheduler = OneCycleLRScheduler(
        optimizer,
        pct_start=0.05,
        cycle_momentum=False,
        max_lr=args.lr,
        div_factor=10,
        final_div_factor=10000,
        total_steps=args.epochs * len(train_loader),
    )

    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"variant {args.variant}, seed {args.seed}, {torch.cuda.get_device_name(0)},"
        f" {parameters / 1e6:.2f}M parameters",
        flush=True,
    )

    for epoch in range(args.epochs):
        started = time.time()
        loss, train_acc = train_one_epoch(model, train_loader, optimizer, scheduler, epoch, args.log_every)
        minutes = (time.time() - started) / 60
        print(f"Epoch {epoch}, Loss {loss:.4f}, Accuracy (train set) {train_acc:.3f}%, {minutes:.1f} min", flush=True)
        if (epoch + 1) % args.val_interval == 0:
            val_acc = accuracy(model, val_loader)
            print(f"Epoch {epoch}, Accuracy (validation set) {val_acc:.3f}%", flush=True)

            eer = evaluate_model(model, max_frames=args.max_frames)
            print(f"Epoch {epoch}, EER (test set) {eer:.3f}%", flush=True)

            save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                SAVE_DIR / f"coursework_{args.variant}_s{args.seed}_model_{epoch:04d}.pth",
                n_classes=n_classes,
                variant=args.variant,
                seed=args.seed,
                val_accuracy=val_acc,
                eer=eer,
            )


if __name__ == "__main__":
    main()
