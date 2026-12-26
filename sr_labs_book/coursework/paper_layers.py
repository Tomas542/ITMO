"""Layers taken from the ReDimNet2 reference implementation, 1D parts only.

Source: https://github.com/PalabraAI/redimnet2 (MIT license), files
redimnet2/layers/{attention,blocks,convnext,layernorm,poolings,redim_structural}.py.
The attention module there is itself copied from Hugging Face wav2vec2.
Only the options used by the released B3 recipe are kept.
"""

import math

import torch
import torch.nn as nn


class ChannelFirstLayerNorm(nn.Module):
    # Layer normalisation over channels for (batch, channels, time) input.

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        variance = (x - mean).pow(2).mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt(variance + self.eps)
        return self.weight[..., None] * x + self.bias[..., None]


class NewGELU(nn.Module):
    # GELU, tanh approximation, as in the reference feed-forward block.

    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))))


class MultiHeadAttention(nn.Module):
    # Self-attention for (batch, time, channels) input.

    def __init__(self, embed_dim, num_heads):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError(f"embed_dim {embed_dim} is not divisible by num_heads {num_heads}")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim ** -0.5
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def shape_heads(self, tensor, length, batch):
        return tensor.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(self, hidden_states):
        batch, length, _ = hidden_states.shape
        query = self.shape_heads(self.q_proj(hidden_states), length, batch)
        key = self.shape_heads(self.k_proj(hidden_states), -1, batch)
        value = self.shape_heads(self.v_proj(hidden_states), -1, batch)
        heads = (batch * self.num_heads, -1, self.head_dim)
        query, key, value = query.view(*heads), key.view(*heads), value.view(*heads)

        weights = torch.softmax(torch.bmm(query, key.transpose(1, 2)) * self.scaling, dim=-1)
        output = torch.bmm(weights, value)
        output = output.view(batch, self.num_heads, length, self.head_dim).transpose(1, 2)
        return self.out_proj(output.reshape(batch, length, self.embed_dim))


class TransformerEncoderLayer(nn.Module):
    # Post-norm transformer block for (batch, channels, time) input.

    def __init__(self, n_state, n_mlp, n_head):
        super().__init__()
        self.attention = MultiHeadAttention(n_state, n_head)
        self.layer_norm = nn.LayerNorm(n_state, eps=1e-6)
        self.intermediate = nn.Linear(n_state, n_mlp)
        self.activation = NewGELU()
        self.output = nn.Linear(n_mlp, n_state)
        self.final_layer_norm = nn.LayerNorm(n_state, eps=1e-6)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = x + self.attention(x)
        x = self.layer_norm(x)
        x = x + self.output(self.activation(self.intermediate(x)))
        return self.final_layer_norm(x).permute(0, 2, 1)


class ConvNeXtLikeBlock1d(nn.Module):
    # Depthwise convolution, batch norm, GELU and pointwise convolution, with a skip connection.

    def __init__(self, channels, kernel_size):
        super().__init__()
        self.depthwise = nn.Conv1d(channels, channels, kernel_size, padding="same", groups=channels)
        self.norm = nn.BatchNorm1d(channels)
        self.activation = nn.GELU()
        self.pointwise = nn.Conv1d(channels, channels, 1)

    def forward(self, x):
        skip = x
        x = self.depthwise(x)
        x = self.norm(x)
        x = self.activation(x)
        x = self.pointwise(x)
        return skip + x


class TimeContextBlock1d(nn.Module):
    # ReDimNet2 1D subblock, block type conv+att: reduce, four depthwise convolutions
    # with kernels 7, 19, 31, 59, one attention layer, expand. Residual, like the reference.

    KERNELS = (7, 19, 31, 59)

    def __init__(self, channels, hidden, n_head=4):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv1d(channels, hidden, 1),
            ChannelFirstLayerNorm(hidden),
        )
        blocks = [ConvNeXtLikeBlock1d(hidden, kernel) for kernel in self.KERNELS]
        self.context = nn.Sequential(*blocks, TransformerEncoderLayer(hidden, hidden, n_head))
        self.expand = nn.Conv1d(hidden, channels, 1)

    def forward(self, x):
        return x + self.expand(self.context(self.reduce(x)))


class AttentiveStatisticsPooling(nn.Module):
    # Attentive statistics pooling with global context (ECAPA-TDNN form), as in the
    # reference ASTP with global_context_att=True. Input (batch, channels, time),
    # output weighted mean and standard deviation per channel, 2 * channels wide.

    def __init__(self, channels, bottleneck=128):
        super().__init__()
        self.linear1 = nn.Conv1d(3 * channels, bottleneck, 1)
        self.linear2 = nn.Conv1d(bottleneck, channels, 1)

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True).expand_as(x)
        std = torch.sqrt(x.var(dim=-1, keepdim=True) + 1e-7).expand_as(x)
        scores = self.linear2(torch.tanh(self.linear1(torch.cat((x, mean, std), dim=1))))
        alpha = torch.softmax(scores, dim=2)
        mean = torch.sum(alpha * x, dim=2)
        variance = torch.sum(alpha * x ** 2, dim=2) - mean ** 2
        return torch.cat([mean, torch.sqrt(variance.clamp(min=1e-7))], dim=1)
