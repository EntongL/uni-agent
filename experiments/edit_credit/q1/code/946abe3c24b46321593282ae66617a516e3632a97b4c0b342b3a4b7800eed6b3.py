import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, H, W, BLOCK_H: tl.constexpr):
    # 3D tensor of shape (B, H, W). Softmax over dim=1 (height), then exp.
    # One program handles one (batch, width) column of length H.
    pid = tl.program_id(0)
    Wb = tl.cdiv(W, BLOCK_H)
    b = pid // Wb
    w = pid % Wb

    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    base = x_ptr + (b * H + w) * W
    ptrs = base + offs[:, None] * W + w

    x = tl.load(ptrs, mask=mask[:, None], other=float("-inf"))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    denom = tl.sum(e, axis=0)
    sm = e / denom
    res = tl.exp(sm)
    tl.store(ptrs, res, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_H = 64
        Wb = triton.cdiv(W, BLOCK_H)
        grid = (B * Wb,)
        _softmax_exp_kernel[grid](x, out, H, W, BLOCK_H=BLOCK_H)
        return out
