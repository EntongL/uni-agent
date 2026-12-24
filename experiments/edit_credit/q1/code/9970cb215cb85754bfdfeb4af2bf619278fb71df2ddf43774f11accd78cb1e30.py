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
def _ltmat_kernel(X, LT, N, BLOCK_SIZE: tl.constexpr):
    # elementwise: LT[row, i, j] = (x_j < x_i) for j < N, 0 else
    row = tl.program_id(0)
    i = tl.program_id(1)
    base = row * N
    i0 = i * BLOCK_SIZE
    i_off = i0 + tl.arange(0, BLOCK_SIZE)
    irow = i_off[:, None]
    i_mask = (i_off < N)[:, None]
    xi = tl.load(X + base + i_off, mask=(i_off < N), other=float("-inf"))
    j = tl.arange(0, BLOCK_SIZE)
    jmask = j < N
    xj = tl.load(X + base + j, mask=jmask, other=float("inf"))
    less = (xj[None, :] < xi[:, None]) & jmask[None, :]
    tl.store(LT + base + irow * N + j[None, :], less, mask=i_mask)


@triton.jit
def _rank_kernel(LT, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    i = tl.program_id(1)
    base = row * N
    i0 = i * BLOCK_SIZE
    i_off = i0 + tl.arange(0, BLOCK_SIZE)
    irow = i_off[:, None]
    i_mask = (i_off < N)[:, None]
    j = tl.arange(0, BLOCK_SIZE)
    jmask = j < N
    lt = tl.load(LT + base + irow * N + j[None, :], mask=i_mask, other=0.0)
    cnt = tl.sum(lt.to(tl.int32), axis=1)
    tl.store(OUT + base + i_off, cnt, mask=(i_off < N))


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
        NB = N // BS
        out_shape = list(x.shape)

        mask = torch.empty(out_shape, device=dev, dtype=torch.bool)
        mask2d = mask.view(R, N)
        _ge_kernel[(R,)](x2d, mask2d, self.threshold, N, BLOCK_SIZE=BS)

        lt = torch.empty((R, N, N), device=dev, dtype=torch.bool)
        lt2d = lt.view(R * N, N)
        _ltmat_kernel[(R, NB)](x2d, lt2d, N, BLOCK_SIZE=BS)

        idx = torch.empty(out_shape, device=dev, dtype=torch.int32)
        idx2d = idx.view(R, N)
        _rank_kernel[(R, NB)](lt, idx2d, N, BLOCK_SIZE=BS)

        return mask, idx
