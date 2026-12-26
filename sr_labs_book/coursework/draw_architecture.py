"""Draw the block diagram of the five architectures to coursework/images/architecture.{png,svg}."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "images"

FRONT, LAB, POOL, HEAD, TIME, AGG, PAPER = (
    "#e4e7eb", "#cfe0f3", "#eeeeee", "#f6f6f6", "#fbdcb8", "#cde8cd", "#dcc8ec",
)
LINE_HEIGHT = 1.6  # axis units; one unit is 0.1 inch

fig = plt.figure(figsize=(19.6, 11.3))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(-10, 190)
ax.set_ylim(11, 122)
ax.set_aspect("equal")
ax.axis("off")


def box(x, y, width, height, text, color=LAB, font_size=8.2):
    ax.add_patch(
        FancyBboxPatch((x, y - height / 2), width, height, boxstyle="round,pad=0.12,rounding_size=0.7", fc=color, ec="#444444", lw=0.9)
    )
    lines = text.split("\n")
    for index, line in enumerate(lines):
        offset = ((len(lines) - 1) / 2 - index) * LINE_HEIGHT
        ax.text(x + width / 2, y + offset, line, ha="center", va="center", fontsize=font_size if index == 0 else font_size - 0.5)


def arrow(x1, y1, x2, y2, color="#333333", style="-"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, linestyle=style, shrinkA=0, shrinkB=0, mutation_scale=9),
    )


# ---- shared front-end --------------------------------------------------------------------------------------
ax.text(-5, 120.3, "Shared front-end, identical in all five architectures", fontsize=10.5, fontweight="bold", va="center")
fy = 113
front = [
    (30, 10, 4.6, "Waveform\n4 s"),
    (42, 12, 4.6, "Whisper log-mel\n80 × 401"),
    (56, 11, 4.6, "conv1\n80→384, k=3"),
    (69, 11, 6.2, "conv2\n384→384\nk=3, stride 2"),
    (82, 30, 6.2, "3 × residual attention block\nself-attention, 6 heads\nMLP 384→1536→384\npre-norm, residual connections"),
    (114, 11, 4.6, "LayerNorm\n384 × 201"),
]
for x, width, height, text in front:
    box(x, fy, width, height, text, FRONT)
for first, second in zip(front, front[1:]):
    arrow(first[0] + first[1], fy, second[0], fy)
ax.text(127, fy, "Whisper tiny encoder: first 3 of its 4 layers, 5.86M parameters, fine-tuned in every run", fontsize=8, va="center")

rows = {"A": 100, "B": 89, "C": 78, "D": 67, "E": 56}
ax.plot([119.5, 119.5, 27, 27], [fy - 2.3, 107.3, 107.3, rows["E"]], color="#333333", lw=0.9)
ax.text(30, 105.2, "encoder output: 384 channels × 201 frames", fontsize=7.6, va="center")


def row_label(letter, title, *rest):
    y = rows[letter]
    arrow(27, y, 30, y)
    ax.text(-5, y + 1.0, title, fontsize=9.2, fontweight="bold", va="center")
    ax.text(-5, y - 1.1, "\n".join(rest), fontsize=7.4, va="center", linespacing=1.4)


# ---- A. lab 6 baseline -------------------------------------------------------------------------------------
row_label("A", "A.  Lab 6 baseline", "3.54M parameters", "after the encoder")
y = rows["A"]
a1 = (30, 33, 6.6, "TDNN (lab 6 block)\nconv 1×1 384→1024, ReLU\nconv 1×1 1024→1024\noutput 1024 × 201", LAB)
a2 = (67, 24, 6.6, "Statistics pooling\nmean and std over time\noutput 2048", POOL)
a3 = (95, 38, 6.6, "Maxout segment layer\n2 × Linear 2048→512, elementwise max\nBatchNorm, output 512-d embedding", HEAD)
for x, width, height, text, color in (a1, a2, a3):
    box(x, y, width, height, text, color)
for first, second in ((a1, a2), (a2, a3)):
    arrow(first[0] + first[1], y, second[0], y)

# ---- B. time-pool side branch ------------------------------------------------------------------------------
row_label("B", "B.  Time-pool side branch", "first coursework model,", "4.98M parameters after the encoder")
y = rows["B"]
box(30, y + 1.9, 33, 3.4, "TDNN 384→1024 at 201 frames")
box(30, y - 2.3, 33, 4.6, "AvgPool ×2 → TDNN 384→1024 at 100 frames\n→ nearest upsample ×2", TIME)
side = [(67, 8, 4.4, "Sum", AGG), (79, 24, 4.4, "Statistics pooling\noutput 2048", POOL), (107, 26, 4.4, "Maxout segment layer\n512-d embedding", HEAD)]
for x, width, height, text, color in side:
    box(x, y, width, height, text, color)
arrow(63, y + 1.9, 67, y + 0.9)
arrow(63, y - 2.3, 67, y - 0.9)
arrow(75, y, 79, y)
arrow(103, y, 107, y)


# ---- C, D, E: stage variants -------------------------------------------------------------------------------
def stage_row(letter, title, parameters, width, frames, note, pooling, pooling_color, stage_color):
    row_label(letter, title, parameters + " parameters", "after the encoder")
    y = rows[letter]
    box(30, y, 17, 6.6, f"Stem\nTDNN 384→{width}\n{width} × {frames[0]}", LAB)
    heights = [6.6, 6.6, 5.0, 5.0, 3.6, 3.6]
    xs = [51 + 10.3 * index for index in range(6)]
    for x, height, count in zip(xs, heights, frames):
        box(x, y, 9.4, height, f"Stage {xs.index(x) + 1}\n{count} frames", stage_color, font_size=7.8)
    arrow(47, y, xs[0], y)
    for first, second in zip(xs, xs[1:]):
        arrow(first + 9.4, y, second, y)
    arrow(xs[-1] + 9.4, y, 115.5, y)
    box(115.5, y, 19, 7.2, f"Weighted sum\nof the stem and the\n6 stage outputs\n{width} × {frames[0]}", AGG, font_size=7.8)
    box(138.5, y, 20, 6.6, pooling, pooling_color, font_size=7.8)
    box(162.5, y, 13, 6.6, "Maxout\n→ 512-d", HEAD, font_size=7.8)
    arrow(134.5, y, 138.5, y)
    arrow(158.5, y, 162.5, y)
    ax.text(51, y - 5.3, note, fontsize=7.5, va="center")


stage_row("C", "C.  1a  stage_full", "22.47M", 1024, [201] * 6,
          "every stage runs at 201 frames · entry convolution 1×1 · block: lab 6 TDNN 1024→1024→1024",
          "Statistics pooling\noutput 2048", POOL, LAB)
stage_row("D", "D.  1b  stage_pool", "41.45M", 1194, [200, 200, 100, 100, 50, 50],
          "time stride of stages 1–6 is 1 1 2 2 4 4, so the blocks run on 200, 200, 100, 100, 50, 50 frames; every stage output is upsampled to 200 · block: lab 6 TDNN 1194→1194→1194",
          "Statistics pooling\noutput 2388", POOL, TIME)
stage_row("E", "E.  2  paper_block", "25.82M", 1194, [200, 200, 100, 100, 50, 50],
          "same stages and strides as D · block: the paper's 1D subblock 1194→48→…→1194, detailed below",
          "Attentive statistics\npooling\noutput 2388", PAPER, TIME)

# ---- detail: the stage -------------------------------------------------------------------------------------
ax.text(-5, 47.5, "Inside every stage of C, D and E, around the block", fontsize=10, fontweight="bold", va="center")
py = 42.5
stage = [
    (-5, 46, "1. Weighted aggregation of all earlier maps\nsoftmax weight per map and channel, equal at the start", AGG),
    (44.5, 33, "2. Entry convolution, W→W\nkernel = time stride: 1×1, 2×2 or 4×4", LAB),
    (81, 38, "3. Block, on the output of the entry convolution\nlab 6 TDNN in C and D, the paper block in E", TIME),
    (122.5, 33, "4. Nearest upsample to 200 frames\nonly when the stride is 2 or 4", TIME),
    (159, 17, "joins the\nlist of maps", AGG),
]
for x, width, text, color in stage:
    box(x, py, width, 6.2, text, color)
for first, second in zip(stage, stage[1:]):
    arrow(first[0] + first[1], py, second[0], py)
ax.text(
    -5,
    36.6,
    "W is 1024 in C and 1194 in D and E. A stage output is not added to the stage input directly: it is kept as a new map, and the next aggregation and the final weighted sum read every map.",
    fontsize=7.8,
    va="center",
)

# ---- detail: the paper's 1D subblock -----------------------------------------------------------------------
ax.text(-5, 31.5, "The paper's 1D subblock used as the stage block in E   (stage input 1194 channels, hidden width 48)", fontsize=10, fontweight="bold", va="center")
qy = 25.5
box(-5, qy, 20, 6.2, "Reduce\nconv 1×1 1194→48\nLayerNorm", PAPER)
kernels = [19 + 10.5 * index for index in range(4)]
for x, kernel in zip(kernels, (7, 19, 31, 59)):
    box(x, qy, 9.6, 4.0, f"k = {kernel}", PAPER)
box(61.5, qy, 48, 6.2, "Attention layer\n4 heads of 12, add input, LayerNorm\nLinear 48→48, GELU, Linear 48→48, add input, LayerNorm", PAPER)
box(112.5, qy, 20, 6.2, "Expand\nconv 1×1 48→1194\nadd the stage input", PAPER)
arrow(15, qy, kernels[0], qy)
for first, second in zip(kernels, kernels[1:]):
    arrow(first + 9.6, qy, second, qy)
arrow(kernels[-1] + 9.6, qy, 61.5, qy)
arrow(109.5, qy, 112.5, qy)
ax.text(39.8, qy - 4.6, "each k box, 48 channels: depthwise conv → BatchNorm → GELU → conv 1×1, then add its input", fontsize=7.8, va="center", ha="center")
ax.plot([-8.5, -8.5], [qy, 16.5], color="#777777", lw=0.9, ls="--")
ax.plot([-8.5, 122.5], [16.5, 16.5], color="#777777", lw=0.9, ls="--")
arrow(122.5, 16.5, 122.5, qy - 3.1, color="#777777", style="--")
ax.text(57.5, 14.3, "stage input, carried around the block and added at the expand step", fontsize=7.4, ha="center", va="center", color="#555555")

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "architecture.png", dpi=170, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(OUT / "architecture.svg", bbox_inches="tight", pad_inches=0.12)
    print(f"wrote {OUT / 'architecture.png'} and architecture.svg")
