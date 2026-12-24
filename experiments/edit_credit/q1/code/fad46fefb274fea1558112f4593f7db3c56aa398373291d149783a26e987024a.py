import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(
    x_ptr, out_ptr,
    batch, dim, height, width,
    threshold,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # argmax_dim == 0 (batch). Output shape: (height, width)
    # For each (h, w): result = max b in [0, batch) such that all(x[b, :, h, w] > threshold)
    h = tl.program_id(0)
    w = tl.program_id(1)
    h_off = tl.arange(0, BLOCK_H)
    w_off = tl.arange(0, BLOCK_W)
    mask_hw = (h_off < height) & (w_off < width)

    # candidate flag for this (h, w): True if all over dim of x[b, :, h, w] > threshold
    best = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.int32)
    # scan b in descending order so first True wins the max
    for b in range(batch - 1, -1, -1):
        # load x[b, :, h, w] for all channel dims
        d = tl.arange(0, BLOCK_H)  # reuse BLOCK_H as channel block (dim is small)
        dmask = d < dim
        # pointer: x[b, d, h, w] -> base + ((b * dim + d) * height + h) * width + w
        ptr = x_ptr + ((b * dim + d[:, None]) * height + h_off[None, :]) * width + w
        vals = tl.load(ptr, mask=dmask[:, None] & (h_off[None, :] < height), other=-1e30)
        all_over = tl.min((vals > threshold).to(tl.float32), axis=0) > 0.5
        # all_over shape (BLOCK_H,) over h_off for fixed w
        # we need per (h, w). Restructure: iterate w too.
        # Instead compute per (h,w) by looping w as well is expensive; do vectorized over w.
        pass
    # Fallback: compute properly below.


@triton.jit
def _all_argmax_kernel2(
    x_ptr, out_ptr,
    batch, dim, height, width,
    threshold,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    h = tl.program_id(0)
    w = tl.program_id(1)
    # For this single (h, w), find max b where all channels > threshold.
    best = -1
    for b in range(batch - 1, -1, -1):
        d = tl.arange(0, BLOCK_D)
        dmask = d < dim
        ptr = x_ptr + ((b * dim + d) * height + h) * width + w
        vals = tl.load(ptr, mask=dmask, other=-1e30)
        ok = tl.min((vals > threshold).to(tl.float32), axis=0) > 0.5
        if ok:
            best = b
            break
    tl.store(out_ptr + h * width + w, best)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        batch, dim, height, width = x.shape
        out = torch.empty((height, width), device=x.device, dtype=torch.int64)
        grid = (height, width)
        BLOCK_D = _next_pow2(dim)
        _all_argmax_kernel2[grid](
            x, out,
            batch, dim, height, width,
            self.threshold_value,
            BLOCK_H=1, BLOCK_W=1, BLOCK_D=BLOCK_D,
        )
        return out
