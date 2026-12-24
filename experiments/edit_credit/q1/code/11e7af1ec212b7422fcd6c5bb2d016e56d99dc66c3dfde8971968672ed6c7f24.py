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
    # rank_i = (#j: b_j < b_i) + (#j<i: b_j == b_i), where b = exact monotone
    # fp32 -> uint32 bit key.  Integer compare is exact and monotone over all
    # real fp32 values, so this equals torch.argsort(x, stable) for fp32.
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask_off = offs < N
    x = tl.load(X + base + offs, mask=mask_off, other=0.0)
    u = x.to(tl.uint32)
    key = tl.where(u < 0x80000000, u | 0x80000000, ~u)
    key = key.to(tl.int32)
    less_ji = (key[None, :] < key[:, None]) & mask_off[None, :] & mask_off[:, None]
    less_i_j = (key[:, None] < key[None, :]) & mask_off[None, :] & mask_off[:, None]
    lt_cnt = tl.sum(less_ji.to(tl.int32), axis=1)
    eq_ji = ~(less_ji | less_i_j)
    eq_pref = eq_ji & (offs[None, :] < offs[:, None])
    eq_cnt = tl.sum(eq_pref.to(tl.int32), axis=1)
    rank = lt_cnt + eq_cnt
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
        _argsort_kernel[(R,)](x2d, idx2d, N, BLOCK_SIZE=BS)

        return mask, idx
