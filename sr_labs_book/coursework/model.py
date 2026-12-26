"""Lab 6 Whisper speaker model, its time-pool branch, and the ReDimNet2 stage variants."""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
LAB6 = ROOT / "lab6"
for path in (str(ROOT), str(LAB6)):
    if path not in sys.path:
        sys.path.insert(0, path)

from exercises_blank import (
    MaxoutSegmentLevel,
    StatPoolLayer,
    TDNNSimple,
    WhisperEncoder,
)
from LossFunction import AAMSoftmaxLoss
from whisper_fbanks import ExtractWhisperFbanks80
from coursework.paper_layers import AttentiveStatisticsPooling, TimeContextBlock1d

# ReDimNet2 B3 stage pattern (Table 1): six stages, time pooled by 2 before stages 3 and 5.
NUM_STAGES = 6
POOL_STAGES = (3, 5)
# The time-pooled stages run their blocks on fewer frames, which frees compute. This is the
# nearest integer width at which the time-pooled embedder costs the same MACs as stage_full
# (measured with eval_checkpoints.count_macs: 5.3719 against 5.3716 GMACs at 4 seconds).
MATCHED_WIDTH = 1194
# Released B3 recipe: the 1D block runs at 1/24 of the map width, with 4 attention heads.
HIDDEN_DIVISOR = 24
N_HEAD = 4

VARIANTS = {
    # name: map width, stages preceded by time pooling, 1D block type, pooling type
    "stage_full": dict(width=1024, pool_stages=()),
    "stage_pool": dict(width=MATCHED_WIDTH, pool_stages=POOL_STAGES),
    "paper_block": dict(width=MATCHED_WIDTH, pool_stages=POOL_STAGES, block="paper", pooling="astp"),
}


def make_stage_block(block, width):
    if block == "tdnn":
        return TDNNSimple(n_layers=1, in_ch=width, out_ch=width)  # the lab 6 block
    if block == "paper":
        hidden = round(width / HIDDEN_DIVISOR / N_HEAD) * N_HEAD
        return TimeContextBlock1d(width, hidden, n_head=N_HEAD)
    raise ValueError(f"unknown block type {block!r}")


class StageWeightedAggregation(nn.Module):
    # Stage-wise weighted aggregation of 1D maps that share a width and a length.
    # One softmax weight per map and channel; equal weights at initialisation.

    def __init__(self, num_maps, width):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(1, num_maps, width, 1))

    def forward(self, maps):
        stacked = torch.stack(maps, dim=1)
        return (torch.softmax(self.weights, dim=1) * stacked).sum(dim=1)


class StageNeck(nn.Module):
    # The ReDimNet2 stage structure placed after the Whisper encoder (paper sections 2.1
    # and 2.2). Every stage output is upsampled (nearest) to the original length T, so the
    # maps can be aggregated together. Each stage aggregates all earlier 1D maps, applies
    # its entry convolution, which keeps the channel count and has kernel equal to its time
    # stride (1x1 when there is none, as in the reference), runs its 1D block at the reduced
    # length, and upsamples again. Going from the unpooled to the time-pooled variant changes
    # only the time stride of stages 3 to 6, as it does from ReDimNet to ReDimNet2. The 2D
    # half of a ReDimNet2 stage is left out: the encoder output has no frequency axis.

    def __init__(self, in_ch=384, width=1024, num_stages=NUM_STAGES, pool_stages=(), block="tdnn"):
        super().__init__()
        self.num_stages = num_stages
        self.pool_stages = frozenset(pool_stages)
        stride = 1
        self.strides = []  # accumulated time stride of each stage, e.g. 1, 1, 2, 2, 4, 4
        for stage in range(1, num_stages + 1):
            if stage in self.pool_stages:
                stride *= 2
            self.strides.append(stride)
        self.time_stride = stride
        self.stem = TDNNSimple(n_layers=1, in_ch=in_ch, out_ch=width)
        self.aggregate = nn.ModuleList(
            [StageWeightedAggregation(index + 1, width) for index in range(num_stages)]
        )
        self.entry = nn.ModuleList(
            [nn.Conv1d(width, width, kernel_size=stride, stride=stride) for stride in self.strides]
        )
        self.blocks = nn.ModuleList([make_stage_block(block, width) for _ in range(num_stages)])
        self.final_aggregate = StageWeightedAggregation(num_stages + 1, width)

    def forward(self, x):
        # The reference crops the input to a multiple of the total time stride.
        length = (x.shape[-1] // self.time_stride) * self.time_stride
        maps = [self.stem(x[..., :length])]
        for index in range(self.num_stages):
            stride = self.strides[index]
            y = self.entry[index](self.aggregate[index](maps))
            y = self.blocks[index](y)
            if stride > 1:
                y = F.interpolate(y, scale_factor=stride, mode="nearest")
            maps.append(y)
        return self.final_aggregate(maps)


class WhisperStages(nn.Module):
    # Whisper encoder followed by the ReDimNet2 stage structure.

    def __init__(self, width, pool_stages, block="tdnn", pooling="stat", freeze_feats=False):
        super().__init__()
        self.preproc = ExtractWhisperFbanks80(pad_data=False)
        self.feat_extractor = WhisperEncoder.build_model(model_name="tiny", load_weight=True, n_layer=-1)
        self.neck = StageNeck(in_ch=384, width=width, pool_stages=pool_stages, block=block)
        if pooling == "astp":
            self.pooling_level = AttentiveStatisticsPooling(width)
        else:
            self.pooling_level = StatPoolLayer.by_string_mode(mode="MV")
        self.segment_level = MaxoutSegmentLevel(input_dim=2 * width, output_dim=512, enable_batch_norm=True)
        self.freeze_feats = freeze_feats

    def forward(self, x):
        x = self.preproc(x)
        if self.freeze_feats:
            with torch.no_grad():
                self.feat_extractor.eval()
                x = self.feat_extractor(x)
        else:
            x = self.feat_extractor(x)

        x = self.neck(x)
        x = self.pooling_level(x)
        x = self.segment_level(x)
        return x


class TimePoolBranch(nn.Module):
    """Halve the time axis, run a TDNN, then restore the original length."""

    def __init__(self, in_ch=384, out_ch=1024):
        super().__init__()
        self.pool = nn.AvgPool1d(kernel_size=2, stride=2)
        self.tdnn = TDNNSimple(n_layers=1, in_ch=in_ch, out_ch=out_ch)

    def forward(self, x):
        # x: (B, C, T)
        target_len = x.shape[-1]
        x = self.pool(x)
        x = self.tdnn(x)
        x = F.interpolate(x, size=target_len, mode="nearest")
        return x


class WhisperTimePool(nn.Module):
    def __init__(self, freeze_feats=False):
        super().__init__()
        self.preproc = ExtractWhisperFbanks80(pad_data=False)
        self.feat_extractor = WhisperEncoder.build_model(model_name="tiny", load_weight=True, n_layer=-1)
        self.full_branch = TDNNSimple(n_layers=1, in_ch=384, out_ch=1024)
        self.pool_branch = TimePoolBranch(in_ch=384, out_ch=1024)
        self.pooling_level = StatPoolLayer.by_string_mode(mode="MV")
        self.segment_level = MaxoutSegmentLevel(input_dim=2048, output_dim=512, enable_batch_norm=True)
        self.freeze_feats = freeze_feats

    def forward(self, x):
        x = self.preproc(x)
        if self.freeze_feats:
            with torch.no_grad():
                self.feat_extractor.eval()
                x = self.feat_extractor(x)
        else:
            x = self.feat_extractor(x)

        full = self.full_branch(x)
        pooled = self.pool_branch(x)
        x = full + pooled
        x = self.pooling_level(x)
        x = self.segment_level(x)
        return x


class MainModel(nn.Module):
    def __init__(self, model, trainfunc):
        super().__init__()
        self.speaker = model
        self.loss = trainfunc

    def forward(self, data, label=None):
        data = data.reshape(-1, data.size()[-1]).cuda()
        embedding = self.speaker(data)
        if label is None:
            return embedding
        embedding = embedding.reshape(1, -1, embedding.size()[-1]).transpose(1, 0).squeeze(1)
        return self.loss(embedding, label)


def build_model(n_classes, variant="time_pool", freeze_feats=False, margin=0.35, scale=32.0):
    if variant == "time_pool":
        speaker = WhisperTimePool(freeze_feats=freeze_feats)
    else:
        speaker = WhisperStages(freeze_feats=freeze_feats, **VARIANTS[variant])
    loss = AAMSoftmaxLoss(nOut=512, nClasses=n_classes, margin=margin, scale=scale)
    return MainModel(speaker, loss)
