import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_mask_kernel(x_ptr, thr, out_ptr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    val = tl.load(x_ptr + row * BLOCK + offs)
    res = (val >= thr).to(tl.int32)
    tl.store(out_ptr + row * BLOCK + offs, res)


@triton.jit
def _bitonic_stage(VAL, IDX, N, BLOCK: tl.constexpr, i, r):
    j = tl.arange(0, BLOCK)
    r_off = i * N - r
    a_off = j + r_off
    a_off = tl.where((a_off >= 0) & (a_off < N), a_off, 0)
    a_val = tl.sum(tl.where(j[None, :] == a_off[:, None], VAL[None, :], 0.0), 1)
    a_idx = tl.sum(tl.where(j[None, :] == a_off[:, None], IDX[None, :], 0), 1)
    b_off = a_off + r
    b_off = tl.where((b_off >= 0) & (b_off < N), b_off, 0)
    b_val = tl.sum(tl.where(j[None, :] == b_off[:, None], VAL[None, :], 0.0), 1)
    b_idx = tl.sum(tl.where(j[None, :] == b_off[:, None], IDX[None, :], 0), 1)
    valid = (a_off >= 0) & (a_off < N)
    if r > 0:
        b_valid = (b_off >= 0) & (b_off < N)
        cmp_ok = tl.where(b_valid, (a_val < b_val), True)
    else:
        b_valid = (b_off >= 0) & (b_off < N)
        cmp_ok = tl.where(b_valid, (a_val > b_val), True)
    sel = tl.where(cmp_ok, 1, 0)
    out_val = tl.where(sel == 1, a_val, b_val)
    out_idx = tl.where(sel == 1, a_idx, b_idx)
    w = tl.where(j[None, :] == a_off[:, None], 1, 0)
    VAL = VAL * (1 - w) + out_val[None, :] * w
    IDX = IDX * (1 - w) + out_idx[None, :] * w
    return VAL, IDX


@triton.jit
def _bitonic_merge(VAL, IDX, N, BLOCK: tl.constexpr, k):
    for r in tl.range(1, k + 1):
        VAL, IDX = _bitonic_stage(VAL, IDX, N, BLOCK, k, r)
    for r in tl.range(k, 0, -1):
        VAL, IDX = _bitonic_stage(VAL, IDX, N, BLOCK, k, r)
    return VAL, IDX


@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    v = tl.load(x_ptr + row * BLOCK + offs).to(tl.float32)
    v = tl.where(v < 0, v + 2.0, v)
    IDX = offs.to(tl.float32)
    VAL = tl.reshape(v, (1, BLOCK))
    IDX = tl.reshape(IDX, (1, BLOCK))
    for k in tl.range(2, BLOCK + 1, 2):
        VAL, IDX = _bitonic_merge(VAL, IDX, N, BLOCK, k)
    IDX = tl.reshape(IDX, (BLOCK,)).to(tl.int64)
    tl.store(out_ptr + row * N + offs, IDX)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[-1]
        B = x.numel() // N
        mask = torch.empty((B, N), dtype=torch.bool, device=x.device)
        idx = torch.empty((B, N), dtype=torch.int64, device=x.device)
        _ge_mask_kernel[(B,)](x, self.threshold, mask, BLOCK=N)
        _argsort_kernel[(B,)](x, idx, N, BLOCK=N)
        return mask, idx
