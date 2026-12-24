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
def _argsort_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask_off = offs < N
    x = tl.load(X + base + offs, mask=mask_off, other=float("inf"))

    rank = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for j in tl.range(0, BLOCK_SIZE):
        other_idx = tl.full((BLOCK_SIZE,), j, dtype=tl.int32)
        is_oob = other_idx >= N
        xj = tl.load(X + base + other_idx, mask=(not is_oob) & mask_off, other=float("inf"))
        less = (xj < x) & (not is_oob)
        rank = rank + tl.sum(less.to(tl.int32), axis=0)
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

        idx = torch.empty(out_shape, device=dev, dtype=torch.int64)
        idx2d = idx.view(R, N)
        _argsort_kernel[(R,)](x2d, idx2d, N, BLOCK_SIZE=BS)

        return mask, idx
