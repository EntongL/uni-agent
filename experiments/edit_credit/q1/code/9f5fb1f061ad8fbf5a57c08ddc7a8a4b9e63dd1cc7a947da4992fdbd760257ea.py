import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_kernel(x32, o32, M, N, D1: tl.constexpr,
                    dim: tl.constexpr, BLOCK: tl.constexpr, NSPLIT: tl.constexpr):
    # per-output unbiased sample std (ddof=1) then sin, FULL fp64 reduction chain.
    # x32: contiguous 2D row-major (M,N) fp32, loaded per element as float64 (no tensor cast).
    # o32: contiguous 2D fp32 OUT (shape (1,N) if dim==0 else (M,1)); flat store.
    # Canonical 1D tl.arange tile; each program handles one reduce line (col if dim==0,
    # row if dim==1) over length R = N (dim0) / M (dim1), split into <=BLOCK tiles.
    # std = sqrt( (sum(x^2) - (sum x)^2 / R) / (R-1) ); sin in fp64 (matches torch fp64
    # std/sin oracle to ~1e-16); only the fp64->fp32 store conversion differs from oracle.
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
    sx = tl.zeros((BLOCK,), tl.float64)
    sxx = tl.zeros((BLOCK,), tl.float64)
    for b in range(0, R, BLOCK):
        i = b + ridx
        off = (rbase + i) * D1 + (cbase + i)
        v = tl.load(x32 + off, mask=i < R, other=0.0).to(tl.float64)
        sx += v
        sxx += v * v
    s1 = tl.sum(sx)
    s2 = tl.sum(sxx)
    var = (s2 - (s1 * s1) / R) / (R - 1)
    std = tl.sqrt(var)
    val = tl.sin(std)
    if dim == 0:
        tl.store(o32 + idx, val)
    else:
        tl.store(o32 + idx * D1, val)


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
            D1 = N
            out_shape = (1, N)
            R = N
            nprog = N
        else:
            D1 = N
            out_shape = (M, 1)
            R = M
            nprog = M
        NSPLIT = min(nprog, 65536)
        BLOCK = triton.next_power_of_2(max(1, R))
        o = torch.empty(out_shape, device=x.device, dtype=x.dtype).reshape(-1)
        grid = (max(1, nprog // NSPLIT), NSPLIT)
        _std_sin_kernel[grid](x, o, M, N, D1, dim, BLOCK, NSPLIT)
        return o.reshape(out_shape)
