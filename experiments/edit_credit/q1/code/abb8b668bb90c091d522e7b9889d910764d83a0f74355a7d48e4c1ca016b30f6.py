import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(X, Out, N, H, W, BLOCK: tl.constexpr):
    # x: (N, C, H, W), C=3, dim=2 -> max over H -> (N, C, W)
    # einsum "ijk->kj" over (N, C, W) -> (W, C): out[w, c] = sum_n x[n, c, w]
    # Each program handles one w column, all c, looping over n.
    w = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    c_mask = c < 3
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for n in range(0, N):
        # load (C, H) tile for this (n, w), reduce max over H
        h = tl.arange(0, BLOCK_H)
        h_mask = h < H
        # x layout: N*C*H*W contiguous -> index n*C*H*W + c*H*W + h*W + w
        ptr = X + (n * 3 * H + 0) * W + w + h * W
        vals = tl.load(ptr + c[:, None] * (H * W) + 0, mask=c_mask[:, None] & h_mask[None, :], other=float('-inf'))
        # Actually index: base + c*(H*W) + h*W
        m = tl.max(vals, axis=1)  # (C,)
        acc += tl.where(c_mask, m, 0.0)
    tl.store(Out + w * 3 + c, acc, mask=c_mask)


@triton.jit
def _max_einsum_kernel_v2(X, Out, N, H, W, BLOCK_H: tl.constexpr):
    w = tl.program_id(0)
    c = tl.arange(0, 4)
    c_mask = c < 3
    acc = tl.zeros([4], dtype=tl.float32)
    for n in range(0, N):
        h = tl.arange(0, BLOCK_H)
        h_mask = h < H
        ptr = X + (n * 3) * H * W + w + h * W + c[:, None] * (H * W)
        vals = tl.load(ptr, mask=c_mask[:, None] & h_mask[None, :], other=float('-inf'))
        m = tl.max(vals, axis=1)
        acc += tl.where(c_mask, m, 0.0)
    tl.store(Out + w * 3 + c, acc, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((W, C), device=x.device, dtype=torch.float32)
        BLOCK_H = triton.next_power_of_2(H)
        _max_einsum_kernel_v2[(W,)](x, out, N, H, W, BLOCK_H=BLOCK_H)
        return out
