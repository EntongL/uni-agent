import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(X, OUT, TH, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask_off = offs < N
    x = tl.load(X + base + offs, mask=mask_off, other=float("-inf"))
    res = x >= TH
    tl.store(OUT + base + offs, res, mask=mask_off)


@triton.jit
def _rank_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # One program per row, one scalar op per element j (no loop, no unroll, no 2D).
    # rank_j = sum_i (x_i < x_j). For a contiguous row tile offs == element index,
    # so this equals the ascending stable argsort index (ties keep earlier index).
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask_off = offs < N
    x = tl.load(X + base + offs, mask=mask_off, other=float("-inf"))
    rank = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for j in tl.range(0, BLOCK_SIZE):
        xj = tl.load(X + base + j, mask=(j < N), other=float("inf"))
        c = tl.sum(((x < xj) & mask_off).to(tl.int32), axis=0)
        rank += tl.where(offs == j, c, 0)
    tl.store(OUT + base + offs, rank, mask=mask_off)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        if x.dim() == 1:
            N = x.numel()
            x2d = x.reshape(1, N)
        else:
            N = x.shape[-1]
            x2d = x.reshape(-1, N)
        R = x2d.shape[0]
        BS = triton.next_power_of_2(N)
        out_shape = list(x.shape)

        mask = torch.empty(out_shape, device=dev, dtype=torch.bool)
        mask2d = mask.view(R, N)
        _ge_kernel[(R,)](x2d, mask2d, self.threshold, N, BLOCK_SIZE=BS)

        idx = torch.empty(out_shape, device=dev, dtype=torch.int32)
        idx2d = idx.view(R, N)
        _rank_kernel[(R,)](x2d, idx2d, N, BLOCK_SIZE=BS)

        return mask, idx
