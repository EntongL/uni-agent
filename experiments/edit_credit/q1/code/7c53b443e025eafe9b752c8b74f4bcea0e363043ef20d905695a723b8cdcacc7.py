import torch
import triton
import triton.language as tl


@triton.jit
def _ge_isneginf_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for off in range(pid * BLOCK, N, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        ge = tl.where(x >= 0.0, 1.0, 0.0)
        out = tl.where(ge == float("-inf"), 1, 0)
        tl.store(Y + idx, out.to(Y.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        x = x.contiguous()
        y = y.contiguous()
        BLOCK = 256
        grid = (256,)
        _ge_isneginf_kernel[grid](x, y, n, BLOCK=BLOCK)
        return y
