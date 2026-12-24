import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- column-0: row-wise per-column max + fp32 exp (numerically stable, non-negative) ----
@triton.jit
def _col0_max_exp_kernel(Xp, Ep, M: tl.constexpr, BLK: tl.constexpr):
    c = tl.program_id(0)
    offs = tl.arange(0, BLK)
    xrow = Xp + offs * M + c                 # column-major: col c is contiguous length-M run
    x = tl.load(xrow, mask=offs < M, other=0.0).to(tl.float32)
    m = tl.max(x, 0)                         # fp32 column max
    e = tl.exp(x - m)                        # stable; e[i]=0 iff x[i] non-finite/underflowed
    tl.store(Ep + offs * M + c, e, mask=offs < M)


# ---- column-1: per-column count_nonzero(softmax) = M - count(e==0), via per-element softmax ----
@triton.jit
def _col1_count_kernel(Xp, Ep, Cp, M: tl.constexpr, BLK: tl.constexpr):
    c = tl.program_id(0)
    offs = tl.arange(0, BLK)
    xrow = Xp + offs * M + c
    x = tl.load(xrow, mask=offs < M, other=0.0).to(tl.float32)
    e = tl.load(Ep + offs * M + c, mask=offs < M, other=0.0)
    s = tl.sum(e, 0)
    # c = 1/sum(e) robust to inf/nan (finite rows -> c>0 finite; degenerate -> finite fallback)
    cval = tl.where((s == 0.0) | tl.isnan(s) | tl.isinf(s), 0.0, 1.0 / s)
    p = e * cval                             # per-element softmax values
    nz = tl.where(p != 0.0, 1, 0)
    cnt = tl.sum(nz, 0)
    tl.store(Cp + c, cnt)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        N, M = x.shape[0], x.shape[1]        # softmax dim=0 -> reduce over rows (len M); count dim=1
        BLK = triton.next_power_of_2(M)
        dev = x.device
        E = torch.empty((N, M), device=dev, dtype=torch.float32)
        out = torch.empty((N,), device=dev, dtype=torch.int32)
        _col0_max_exp_kernel[(N,)](x, E, M=M, BLK=BLK)
        _col1_count_kernel[(N,)](x, E, out, M=M, BLK=BLK)
        return out.to(torch.int64)
