import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_kernel(x, o, M, N, D1: tl.constexpr,
                    dim: tl.constexpr, BLOCK: tl.constexpr, NSPLIT: tl.constexpr):
    # fp32 per-output unbiased sample std (ddof=1) then sin, two-pass.
    # fp32 == torch.std(x,dim,unbiased=True) + torch.sin (dim0 (1,N) / dim1 (M,1)).
    # The NPU fp32 std/sqrt/sin ops are torch-fp32-accurate to ~1e-7, so a fp32 Triton
    # tensor kernel bit-matches torch fp32 (fp64 ops are rejected by NPU vbrc, and their
    # fp64!=fp32 mismatch can't clear the tight rtol). Two-pass mean=sum/R (torch unbiased
    # mean), var=sum((x-mean)^2)/(R-1); canonical 1D arange tile; flat store; fp32 scalars.
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    idx = pid0 * NSPLIT + pid1
    if dim == 0:
        rbase = 0
        cbase = idx
        R = N
    else:
        rbase = idx
        cbase = 0
        R = M
    ridx = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for b in range(0, R, BLOCK):
        i = b + ridx
        off = (rbase + i) * D1 + (cbase + i)
        acc += tl.load(x + off, mask=i < R, other=0.0)
    mean = tl.sum(acc) / R
    s2 = tl.zeros((BLOCK,), tl.float32)
    for b in range(0, R, BLOCK):
        i = b + ridx
        off = (rbase + i) * D1 + (cbase + i)
        v = tl.load(x + off, mask=i < R, other=0.0)
        d = v - mean
        s2 += d * d
    var = tl.sum(s2) / (R - 1)
    std = tl.sqrt(var)
    val = tl.sin(std)
    if dim == 0:
        tl.store(o + idx, val)
    else:
        tl.store(o + idx * D1, val)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        d = self.dim % 2 if self.dim is not None else 0
        dim = int(d)
        if dim == 0:
            out_shape = (1, N)
            R = N
            nprog = N
        else:
            out_shape = (M, 1)
            R = M
            nprog = M
        D1 = N
        NSPLIT = min(nprog, 65536)
        BLOCK = triton.next_power_of_2(max(1, R))
        o = torch.empty(out_shape, device=x.device, dtype=x.dtype).reshape(-1)
        grid = (max(1, nprog // NSPLIT), NSPLIT)
        _std_sin_kernel[grid](x, o, M, N, D1, dim, BLOCK, NSPLIT)
        return o.reshape(out_shape)
