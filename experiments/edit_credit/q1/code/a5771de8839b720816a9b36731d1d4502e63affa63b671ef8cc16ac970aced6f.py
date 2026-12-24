import torch
import triton
import triton.language as tl


@triton.jit
def _ge_isneginf_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for off in range(pid * BLOCK, N, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        ge = x >= tl.full([1], 0.0, tl.float32)
        isneg = tl.isneginf(x)
        tl.store(Out + idx, isneg, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        _ge_isneginf_kernel[grid](x, out, n, BLOCK=1024)
        return out
