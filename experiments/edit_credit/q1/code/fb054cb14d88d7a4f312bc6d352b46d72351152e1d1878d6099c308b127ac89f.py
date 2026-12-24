import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(Xp, Biasp, Outp, B, N, BLOCK: tl.constexpr):
    # Fixed 256-program grid (see forward). Each program handles a disjoint
    # subset of rows, looping with tl.num_programs(0) as the stride.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for r in range(pid, B, nprog):
        base = r * N
        acc = tl.zeros((), dtype=tl.int32)
        for s in range(0, N, BLOCK):
            offs = s + tl.arange(0, BLOCK)
            m = offs < N
            v = tl.load(Xp + base + offs, mask=m, other=0.0)
            # Per-row "any nonzero": OR of scalar reductions. The loop-carried
            # variable stays a scalar int32, which the Ascend backend requires.
            acc = acc | tl.max(tl.where(v != 0.0, 1, 0), axis=0)
        # any(x, dim=1) -> 1.0 / 0.0, then + bias (bias loaded once per program
        # is exact, as it is the same scalar the reference adds).
        y = tl.where(acc > 0, 1.0, 0.0) + tl.load(Biasp)
        # GELU in exact (non-tanh) form, matching torch.nn.GELU(approximate='none'):
        #   0.5 * y * (1 + erf(y / sqrt(2)))
        # tl.erf lowers to the device libm erf (the same math torch uses for the
        # exact GELU), so no hand-rolled erf polynomial is needed.
        out = 0.5 * y * (1.0 + tl.erf(y * 0.7071067811865476))
        tl.store(Outp + r, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B, 1), device=x.device, dtype=x.dtype)
        # Fixed 256-program grid; rows are distributed across programs via the
        # tl.num_programs(0) stride loop inside the kernel (grid is not min()).
        _any_gelu_kernel[(256,)](x, self.bias, out, B, N, BLOCK=1024)
        return out
