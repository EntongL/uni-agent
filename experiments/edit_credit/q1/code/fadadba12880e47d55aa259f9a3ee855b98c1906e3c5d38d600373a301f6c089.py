import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, H, W, BLOCK_H: tl.constexpr):
    # x has shape (B, H, W) and is contiguous. dim=1 (H) is the contiguous axis.
    # Compute softmax over dim=1. One program handles one (b, w) column of length H.
    pid = tl.program_id(0)
    Wb = tl.cdiv(W, BLOCK_H)
    b = pid // Wb
    w = pid % Wb

    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    ptrs = x_ptr + b * (H * W) + offs * W + w
    x = tl.load(ptrs, mask=mask, other=float("-inf"))
    x_max = tl.max(x)
    e = tl.exp(x - x_max)
    denom = tl.sum(e)
    sm = e / denom
    tl.store(ptrs, sm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(H)
        Wb = triton.cdiv(W, BLOCK_H)
        grid = (B * Wb,)
        _softmax_kernel[grid](x, out, H, W, BLOCK_H=BLOCK_H)
        return out
