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
def _sort_stage(v, idx, N, BLOCK: tl.constexpr, k, r):
    j = tl.arange(0, BLOCK)
    v1 = tl.reshape(v, (1, BLOCK))
    i1 = tl.reshape(idx, (1, BLOCK))
    a_off = k * N - r
    a_off = tl.where((a_off >= 0) & (a_off < N), a_off, 0)
    b_off = a_off + r
    b_off = tl.where((b_off >= 0) & (b_off < N), b_off, 0)
    a_val = tl.sum(tl.where(j[None, :] == a_off[:, None], v1[None, :], 0.0), 1)
    a_idx = tl.sum(tl.where(j[None, :] == a_off[:, None], i1[None, :], 0), 1)
    b_val = tl.sum(tl.where(j[None, :] == b_off[:, None], v1[None, :], 0.0), 1)
    b_idx = tl.sum(tl.where(j[None, :] == b_off[:, None], i1[None, :], 0), 1)
    b_valid = (b_off >= 0) & (b_off < N)
    if r > 0:
        cmp_ok = tl.where(b_valid, (a_val < b_val), True)
    else:
        cmp_ok = tl.where(b_valid, (a_val > b_val), True)
    sel = tl.where(cmp_ok, 1, 0)
    out_val = tl.where(sel == 1, a_val, b_val)
    out_idx = tl.where(sel == 1, a_idx, b_idx)
    w = tl.where(j[None, :] == a_off[:, None], 1, 0)
    v1 = v1 * (1 - w) + out_val[None, :] * w
    i1 = i1 * (1 - w) + out_idx[None, :] * w
    return tl.reshape(v1, (BLOCK,)), tl.reshape(i1, (BLOCK,))


@triton.jit
def _sort_block(v, idx, N, BLOCK: tl.constexpr):
    for k in tl.range(2, BLOCK + 1, 2):
        for r in tl.range(1, k + 1):
            v, idx = _sort_stage(v, idx, N, BLOCK, k, r)
        for r in tl.range(k, 0, -1):
            v, idx = _sort_stage(v, idx, N, BLOCK, k, r)
    return v, idx


@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    v = tl.load(x_ptr + row * BLOCK + offs).to(tl.float32)
    v = tl.where(v < 0, v + 2.0, v)
    idx = offs.to(tl.float32)
    v, idx = _sort_block(v, idx, N, BLOCK)
    idx = idx.to(tl.int64)
    tl.store(out_ptr + row * N + offs, idx)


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
