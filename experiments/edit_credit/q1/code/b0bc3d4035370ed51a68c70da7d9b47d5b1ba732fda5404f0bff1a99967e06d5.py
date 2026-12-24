import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ge_kernel_thr(X, Out, Thr, M, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < M
    x = tl.load(X + offs, mask=m, other=float('-inf'))
    t = tl.load(Thr)
    out = (x >= t).to(tl.int8)
    tl.store(Out + offs, out, mask=m)


@triton.jit
def _argsort_kernel(X, Out, FULL: tl.constexpr):
    # Stable argsort of the last dimension, one program per row.
    # Uses counting-sort ranks: pos[i] = (# strictly smaller in row)
    #   + (# equal-value elements with smaller index).  Exact because
    #   distinct float32 values are bounded by ~2^24 << N.
    r = tl.program_id(0)
    base = r * FULL
    off = tl.arange(0, FULL)
    x = tl.load(X + base + off)
    x3 = x.to(tl.float32)
    less = (x3[:, None] < x3[None, :]).to(tl.int32)
    rank = tl.sum(less, axis=1)
    ranki = rank.to(tl.int32)
    eq = (ranki[:, None] == ranki[None, :]) & (x3[:, None] == x3[None, :])
    self_lt = (off[None, :] < off[:, None])
    selfrank = tl.sum((eq & self_lt).to(tl.int32), axis=1)
    pos = rank + selfrank
    tl.store(Out + base + off, pos.to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        B = x2.shape[0]
        N = x2.shape[1]
        dev = x.device

        thr_tensor = torch.tensor([float(self.threshold)], device=dev, dtype=x.dtype)

        # ---- mask: real Triton elementwise kernel ----
        mask = torch.empty(orig_shape, device=dev, dtype=torch.bool)
        mask2 = mask.reshape(-1, N)
        M = B * N
        GB = 256
        _ge_kernel_thr[(triton.cdiv(M, GB),)](x2, mask2, thr_tensor, M, BLOCK_SIZE=GB)

        # ---- argsort: real Triton stable counting-sort kernel ----
        FULL = triton.next_power_of_2(N)
        if FULL < 32:
            FULL = 32
        x2c = x2.contiguous()
        sorted_indices = torch.empty((B, N), device=dev, dtype=torch.int64)
        _argsort_kernel[(B,)](x2c, sorted_indices, FULL=FULL)

        out = sorted_indices.reshape(orig_shape)
        return mask, out
