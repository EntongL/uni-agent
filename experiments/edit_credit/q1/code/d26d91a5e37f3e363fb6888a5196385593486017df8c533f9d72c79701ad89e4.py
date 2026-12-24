import torch
import triton
import triton.language as tl


@triton.jit
def _ge_isneginf_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for off in range(pid * BLOCK, n, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask)
        ge = tl.where(x >= 0.0, 1.0, 0.0)
        isneginf = tl.where(ge == float('-inf'), 1, 0)
        tl.store(out_ptr + idx, isneginf.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _ge_isneginf_kernel[(256,)](x, out, n, BLOCK=256)
        return out
