import torch
import triton
import triton.language as tl


@triton.jit
def _cat_kernel(x1, x2, out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, n, num_progs * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n
        a = tl.load(x1 + offs, mask=mask)
        tl.store(out + offs, a, mask=mask)
        b = tl.load(x2 + offs, mask=mask)
        tl.store(out + n + offs, b, mask=mask)


@triton.jit
def _equal_kernel(x1, x2, out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, n, num_progs * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n
        a = tl.load(x1 + offs, mask=mask)
        b = tl.load(x2 + offs, mask=mask)
        eq = (a == b)
        tl.store(out + offs, eq.to(out.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        n = x1.numel()
        cat_result = torch.empty(
            (2 * n,), dtype=x1.dtype, device=x1.device
        )
        equal_result = torch.empty(
            (n,), dtype=torch.bool, device=x1.device
        )
        BLOCK = 256
        grid = (256,)
        _cat_kernel[grid](x1, x2, cat_result, n, BLOCK=BLOCK)
        _equal_kernel[grid](x1, x2, equal_result, n, BLOCK=BLOCK)
        return equal_result, cat_result
