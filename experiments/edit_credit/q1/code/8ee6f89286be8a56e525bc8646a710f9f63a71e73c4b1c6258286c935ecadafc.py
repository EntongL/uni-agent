import torch
import triton
import triton.language as tl


@triton.jit
def _ge_mul_kernel(X, OUT, total, threshold, multiplier, TILE: tl.constexpr):
    # Each program handles a contiguous chunk of the flattened tensor.
    # Grid is fixed; loop tiles within this program's chunk.
    nprog = tl.num_programs(0)
    pid = tl.program_id(0)
    # total work items = total; split across nprog programs
    per = (total + nprog - 1) // nprog
    start = pid * per
    end = start + per
    i = start
    while i < end:
        offs = i + tl.arange(0, TILE)
        mask = offs < end
        v = tl.load(X + offs, mask=mask)
        result = (v >= threshold) * multiplier
        tl.store(OUT + offs, result, mask=mask)
        i += TILE


class ModelNew(torch.nn.Module):
    def __init__(self, threshold, multiplier):
        super(ModelNew, self).__init__()
        self.threshold = threshold
        self.multiplier = multiplier

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        # fixed grid; keep it small and valid
        grid = (1,)
        _ge_mul_kernel[grid](x, out, total, self.threshold, self.multiplier, TILE=128)
        return out
