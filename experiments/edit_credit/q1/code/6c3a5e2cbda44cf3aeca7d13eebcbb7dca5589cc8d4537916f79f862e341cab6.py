import torch
import triton
import triton.language as tl


@triton.jit
def _ge_isneginf_kernel(X, Out, N, scalar, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        # reference: ge(x, scalar) -> isneginf(x)
        ge = x >= scalar
        isneginf = x == float("-inf")
        res = tl.where(ge, isneginf, False)
        tl.store(Out + idx, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.bool)
        n = x.numel()
        BLOCK = 256
        grid = (256,)
        _ge_isneginf_kernel[grid](x, out, n, self.scalar, BLOCK=BLOCK)
        return out
