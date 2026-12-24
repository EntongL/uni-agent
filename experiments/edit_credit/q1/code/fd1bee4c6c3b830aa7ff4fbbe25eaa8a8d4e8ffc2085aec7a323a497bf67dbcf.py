import torch
import triton
import triton.language as tl


@triton.jit
def _sig_sin_kernel(X, Out, TOTAL, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = TOTAL
    # loop tiles with fixed grid
    base = pid * BLOCK
    while base < total:
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        vals = tl.load(X + offs, mask=mask)
        res = tl.sigmoid(tl.sin(vals))
        tl.store(Out + offs, res, mask=mask)
        base += tl.num_programs(0) * BLOCK


class ModelNew(torch.nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 8192
        fixed_grid = 64
        grid = (fixed_grid,)
        _sig_sin_kernel[grid](x, out, total, BLOCK=BLOCK)
        return out
