import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(
    x_ptr,
    out_ptr,
    add_scalar,
    minv,
    maxv,
    nbins,
    total,
    BLOCK_SIZE: tl.constexpr,
    NUM_BINS: tl.constexpr,
):
    # All-fp32 histogram of x+add_scalar over nbins bins in [minv,maxv].
    # out (nbins fp32) is pre-zeroed; each program adds its exact per-bin count
    # (integer via masked int32 indicator + tl.sum(axis=0)) with atomic_add,
    # so out[b] == sum_i 1{x_i in bin b} (== torch.histc count, pre-normalize).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = offs < total
    xb = tl.load(x_ptr + offs, mask=row, other=0.0)  # fp32
    xs = xb + add_scalar                             # fp32 add
    lo = tl.floor((xs - minv) / (maxv - minv) * nbins)
    hi = tl.floor((xs - minv) / (maxv - minv) * nbins + 1.0)
    lo = tl.maximum(lo, 0.0)
    hi = tl.minimum(hi, nbins)
    jb = tl.arange(0, NUM_BINS)
    inside = (jb[None, :] >= lo[:, None]) & (jb[None, :] < hi[:, None]) & row[:, None]
    ind = tl.where(inside, 1, 0).to(tl.int32)  # [B, NB] int32 exact per-element counts
    cnt = tl.sum(ind, axis=0)                   # [NB] int32 per-program counts
    tl.atomic_add(out_ptr + jb, cnt.to(tl.float32))


@triton.jit
def _finalize_kernel(
    out_ptr,
    nbins,
    minv,
    maxv,
    NUM_BINS: tl.constexpr,
):
    # torch.histc returns density = count * nbins / (max - min).
    b = tl.arange(0, NUM_BINS)
    c = tl.load(out_ptr + b)
    tl.store(out_ptr + b, c * (nbins / (maxv - minv)))


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        device = x.device
        x = x.float().contiguous()
        total = x.numel()
        nbins = 10
        minv = 0.0
        maxv = 1.0
        out = torch.zeros(nbins, dtype=torch.float32, device=device)
        BLOCK_SIZE = 128
        P = triton.cdiv(total, BLOCK_SIZE)
        _histc_kernel[(P,)](
            x, out, float(self.add_scalar), minv, maxv, nbins, total,
            BLOCK_SIZE=BLOCK_SIZE, NUM_BINS=nbins,
        )
        _finalize_kernel[(1,)](out, nbins, minv, maxv, NUM_BINS=nbins)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1.0]
