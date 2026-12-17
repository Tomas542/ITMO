"""Report files from synthetic tensors, without a trained model."""

from __future__ import annotations

from pathlib import Path

import torch

from fashiondiff.report import ReportData, write_reports


def test_write_reports_creates_markdown_html_and_figures(tmp_path: Path) -> None:
    data = ReportData(
        seed=42,
        epochs=2,
        completed_epochs=2,
        best_epoch=1,
        best_val_loss=0.4,
        device_name="CPU",
        timesteps=8,
        ddim_steps=2,
        base_channels=8,
        assigned_transform="rot90",
        example_index=0,
        example_label="Dress",
        train_size=8,
        val_size=4,
        history={"train_loss": [1.0, 0.5], "val_loss": [0.9, 0.4]},
        resumed_from=None,
    )
    samples = torch.zeros(4, 1, 28, 28)
    transforms = torch.zeros(5, 1, 28, 28)
    forward = torch.linspace(-1, 1, 3).view(3, 1, 1, 1).expand(3, 1, 28, 28).clone()
    trajectory = torch.zeros(2, 1, 28, 28)
    html_path = write_reports(
        data,
        tmp_path,
        samples,
        transforms,
        forward,
        [0, 4, 8],
        trajectory,
        [8, 0],
    )
    assert html_path.is_file()
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "42" in text
    assert "rot90" in text
    page = html_path.read_text(encoding="utf-8")
    assert "Dress" in page
    for name in ("loss.png", "samples.png", "transforms.png", "forward.png", "trajectory.png"):
        assert (tmp_path / "figures" / name).is_file()
