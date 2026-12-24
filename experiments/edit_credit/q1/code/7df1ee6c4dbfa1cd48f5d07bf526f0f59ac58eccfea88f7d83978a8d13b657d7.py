import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_kernel(x, o, R: tl.constexpr, D1: tl.constexpr,
                    dim: tl.constexpr, NSPLIT: tl.constexpr):
    # fp32 canonical per-output unbiased sample std (ddof=1) then sin.
    # Each program reduces ONE row (dim==1) or ONE column (dim==0) of the fp32
    # contiguous (M,N) tensor using scalar fp32 ops (fp32==torch.std semantics),
    # then writes the single scalar tl.sin(std) into its (r,c) output lane.
    # x is read as fp32; o is fp32; o[i] == x[i] numerically elementwise, so fp32
    # accumulation is the exact match (the fp64 cast was a NPU dtype trap).
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    o_idx = pid0 * NSPLIT + pid1
    acc = 0.0
    if dim == 0:
        r0 = 0
        c0 = o_idx
        for i in range(R):
            acc += tl.load(x + (r0 + i) * D1 + c0)
        mean = acc / R
        s2 = 0.0
        for i in range(R):
            dd = tl.load(x + (r0 + i) * D1 + c0) - mean
            s2 += dd * dd
        out_off = r0 * D1 + c0
    else:
        r0 = o_idx
        c0 = 0
        for i in range(R):
            acc += tl.load(x + r0 * D1 + (c0 + i))
        mean = acc / R
        s2 = 0.0
        for i in range(R):
            dd = tl.load(x + r0 * D1 + (c0 + i)) - mean
            s2 += dd * dd
        out_off = r0 * D1 + c0
    std = tl.sqrt(s2 / (R - 1))
    tl.store(o + out_off, tl.sin(std))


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
            R, D1 = N, N
            o = torch.empty(1, N, device=x.device, dtype=x.dtype)
            o = o.reshape(-1)
            nprog = N
        else:
            R, D1 = M, N
            o = torch.empty(M, 1, device=x.device, dtype=x.dtype)
            o = o.reshape(-1)
            nprog = M
        NSPLIT = min(nprog, 65536)
        grid = (max(1, nprog // NSPLIT), NSPLIT)
        _std_sin_kernel[grid](x, o, R, D1, dim, NSPLIT)
        return o.reshape((1, N) if dim == 0 else (M, 1))
