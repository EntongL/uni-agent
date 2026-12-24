import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_f64_kernel(x32, o32, M, N,
                        dim: tl.constexpr, D1: tl.constexpr, R: tl.constexpr,
                        OUTN: tl.constexpr, NSPLIT: tl.constexpr):
    # x32: contiguous 2D row-major (M,N) fp32 (real data; fp32 read for precision parity).
    # o32: 2D fp32 OUT buffer; write the per-output sin(std) into a (0,col) lane.
    # o32 has shape (1, OUTN) for dim==0 and (M,1) for dim==1 (both contiguous).
    # Per-output unbiased sample std (ddof=1) then sin, fp64-accumulated == torch.std(ddof=1)
    # identity reduction; final tl.sin computed in fp32 (matches torch fp32 sin).
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    o = pid0 * NSPLIT + pid1

    x = x32.to(tl.float64)

    if dim == 0:
        # reduce rows 0..R-1 of column o; R = N.
        col = o
        s = tl.zeros((1,), tl.float64)
        for i in range(R):
            s += x[i, col]
        mean = s / (R.to(tl.float64))
        acc = tl.zeros((1,), tl.float64)
        for i in range(R):
            d = x[i, col] - mean
            acc += d * d
        var = acc / (R - 1).to(tl.float64)
        std = tl.sqrt(var)
        oc = o
        tl.store(o32 + 0 * D1 + oc, tl.sin(std.to(tl.float32)))
    else:
        # reduce cols 0..R-1 of row o; R = M.
        row = o
        s = tl.zeros((1,), tl.float64)
        for i in range(R):
            s += x[row, i]
        mean = s / (R.to(tl.float64))
        acc = tl.zeros((1,), tl.float64)
        for i in range(R):
            d = x[row, i] - mean
            acc += d * d
        var = acc / (R - 1).to(tl.float64)
        std = tl.sqrt(var)
        orow = o
        tl.store(o32 + orow * D1 + 0, tl.sin(std.to(tl.float32)))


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
            R = N
            OUTN = N
            D1 = N
            out_shape = (1, N)
            nprog = N
        else:
            R = M
            OUTN = M
            D1 = 1
            out_shape = (M, 1)
            nprog = M

        NSPLIT = min(nprog, 65536)
        o32 = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        grid = (max(1, nprog // NSPLIT), NSPLIT)
        _std_sin_f64_kernel[grid](x, o32, M, N, dim, D1, R, OUTN, NSPLIT)
        return o32.reshape(out_shape)
