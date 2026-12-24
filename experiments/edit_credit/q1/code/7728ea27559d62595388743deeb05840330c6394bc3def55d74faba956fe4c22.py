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
    # program handles one row; for each element j (block) compute rank_j =
    # number of i with x_i < x_j. Stable ascending argsort. All 1D, no 2D tiles.
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask_off = offs < N
    x = tl.load(X + base + offs, mask=mask_off, other=float("-inf"))
    rank = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for j in tl.range(0, BLOCK_SIZE):
        xj = tl.load(X + base + j, mask=(j < N), other=float("inf"))
        less = (x < xj) & (offs < N)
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

        idx = torch.empty(out_shape, device=dev, dtype=torch.int32)
        idx2d = idx.view(R, N)
        _rank_kernel[(R,)](x2d, idx2d, N, BLOCK_SIZE=BS)

        return mask, idx
