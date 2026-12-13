"""Shared FP16 UMT5 residual scaling for reference and board checks."""

from functools import partial

import torch


def scale_umt5_residual(encoder):
    scale = 1 / 16

    def block_forward(block, first, x, mask=None, pos_bias=None):
        if first:
            x = x * scale
        bias = pos_bias if block.shared_pos else block.pos_embedding(x.size(1), x.size(1))
        x = x + block.attn(block.norm1(x), mask=mask, pos_bias=bias)
        x = x + block.ffn(block.norm2(x))
        if not torch.isfinite(x).all():
            raise ValueError("缩放后的 UMT5 残差超出 FP16 范围")
        return x

    if len(encoder.blocks) != 24:
        raise ValueError("残差缩放仅对已验证的 24 层 FastWAM UMT5 启用")
    blocks = encoder.blocks[19:]
    if any(block.attn.o.bias is not None or block.ffn.fc2.bias is not None for block in blocks):
        raise ValueError("残差缩放要求 UMT5 输出投影没有偏置")

    # shortcut: fixed scale for the tested blocks, validate the full prompt envelope before porting.
    for index, block in enumerate(blocks):
        block.attn.o.weight.mul_(scale)
        block.ffn.fc2.weight.mul_(scale)
        block.norm1.eps *= scale ** 2
        block.norm2.eps *= scale ** 2
        block.forward = partial(block_forward, block, index == 0)
    encoder.norm.eps *= scale ** 2
    return scale
