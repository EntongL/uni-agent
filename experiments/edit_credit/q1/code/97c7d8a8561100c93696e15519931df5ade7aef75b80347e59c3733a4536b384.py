import torch
import triton
import triton.language as tl


@triton.jit
def _ge_isneginf_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        ge = x >= 0.0
        isneg = (ge == float("-inf"))
        tl.store(Out + idx, isneg, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 1024
        grid = (256,)
        _ge_isneginf_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
