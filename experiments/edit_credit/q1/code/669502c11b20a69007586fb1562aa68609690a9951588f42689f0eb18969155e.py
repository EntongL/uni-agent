import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_reduction_kernel(Xp, AnyOutp, B, N, BLOCK: tl.constexpr):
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
            # Per-row "any nonzero": OR of scalar reductions (loop-carried var
            # stays a scalar int32, which the Ascend backend requires).
            acc = acc | tl.max(tl.where(v != 0.0, 1, 0), axis=0)
        tl.store(AnyOutp + r, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        any_flags = torch.empty((B,), device=x.device, dtype=torch.int32)
        # Fixed 256-program grid; rows are distributed across programs via the
        # tl.num_programs(0) stride loop inside the kernel (grid is not min()).
        _any_reduction_kernel[(256,)](x, any_flags, B, N, BLOCK=1024)
        # Per-row any -> float (1.0 / 0.0), add the bias, then the exact GELU
        # module the reference uses (approximate='none') for bit-exact results.
        y = any_flags.to(x.dtype) * 1.0 + self.bias
        return self.gelu(y).reshape(B, 1)
