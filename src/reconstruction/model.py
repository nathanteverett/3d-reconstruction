"""Full joint-time attention, written independently for the E01 experiment."""
import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError("Embedding width must divide evenly into heads")
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)

    def forward(self, tokens):
        batch, length, width = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        return self.output(attended.transpose(1, 2).reshape(batch, length, width))


class Block(nn.Module):
    def __init__(self, width, heads, expansion):
        super().__init__()
        self.norm_attention = nn.LayerNorm(width)
        self.attention = Attention(width, heads)
        self.norm_ffn = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, expansion * width), nn.GELU(),
                                 nn.Linear(expansion * width, width))

    def forward(self, tokens):
        tokens = tokens + self.attention(self.norm_attention(tokens))
        return tokens + self.ffn(self.norm_ffn(tokens))


class Reconstructor(nn.Module):
    def __init__(self, context=27, joints=13, width=128, heads=4, blocks=4, ffn_expansion=4):
        super().__init__()
        self.context, self.joints = context, joints
        self.input = nn.Linear(3, width)
        self.joint_position = nn.Parameter(torch.empty(1, 1, joints, width))
        self.time_position = nn.Parameter(torch.empty(1, context, 1, width))
        nn.init.normal_(self.joint_position, std=0.02)
        nn.init.normal_(self.time_position, std=0.02)
        self.blocks = nn.Sequential(*(Block(width, heads, ffn_expansion) for _ in range(blocks)))
        self.norm = nn.LayerNorm(width)
        self.coordinates = nn.Linear(width, 3)

    def forward(self, observations):
        batch, time, joints, features = observations.shape
        if (time, joints, features) != (self.context, self.joints, 3):
            raise ValueError(f"Expected [B,{self.context},{self.joints},3], got {observations.shape}")
        tokens = self.input(observations) + self.joint_position + self.time_position
        tokens = self.blocks(tokens.flatten(1, 2))
        return self.coordinates(self.norm(tokens)).reshape(batch, time, joints, 3)


def position_mse(prediction, target, validity):
    """Index valid joints before subtraction, so missing NaNs cannot pollute gradients."""
    if not bool(validity.any()):
        raise ValueError("No valid target joints in this batch")
    return (prediction[validity] - target[validity]).square().mean()
