"""Train the FashionMNIST DDPM and write the report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import torch  # noqa: E402

from fashiondiff.config import TrainConfig  # noqa: E402
from fashiondiff.train_loop import train  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command line options. Defaults reproduce the reported run."""
    parser = argparse.ArgumentParser(description="DDPM для FashionMNIST и детерминированный DDIM")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--val-size", type=int, default=1000)
    parser.add_argument("--sample-count", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Fix the seed inside ``train`` and run until ``--epochs``."""
    args = parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA недоступна", file=sys.stderr)
        raise SystemExit(1)
    config = TrainConfig(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        base_channels=args.base_channels,
        timesteps=args.timesteps,
        ddim_steps=args.ddim_steps,
        val_size=args.val_size,
        sample_count=args.sample_count,
    )
    report = train(
        config,
        device,
        data_dir=args.data_dir,
        weights_dir=args.weights_dir,
        reports_dir=args.reports_dir,
        resume=args.resume,
    )
    print(f"Отчёт: {report}", flush=True)


if __name__ == "__main__":
    main()
