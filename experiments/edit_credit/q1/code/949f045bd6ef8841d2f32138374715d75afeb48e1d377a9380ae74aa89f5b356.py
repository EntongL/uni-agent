import torch
import triton
import triton.language as tl


@triton.jit
def _equal_kernel(x1, x2, out, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    a = tl.load(x1 + offs, mask=mask, other=0.0)
    b = tl.load(x2 + offs, mask=mask, other=0.0)
    tl.store(out + offs, (a == b).to(out.dtype.element_ty), mask=mask)


@triton.jit
def _cat_kernel(x1, x2, out, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < (2 * numel)
    in_first = offs < numel
    a = tl.load(x1 + offs, mask=mask & in_first, other=0.0)
    b = tl.load(x2 + (offs - numel), mask=mask & (~in_first), other=0.0)
    tl.store(out + offs, tl.where(in_first, a, b), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        numel = x1.numel()
        equal_result = torch.empty((numel,), dtype=torch.bool, device=x1.device)
        cat_result = torch.empty((2 * numel,), dtype=x1.dtype, device=x1.device)
        BLOCK = 256
        grid = (triton.cdiv(numel, BLOCK),)
        _equal_kernel[grid](x1, x2, equal_result, numel, BLOCK=BLOCK)
        _cat_kernel[grid](x1, x2, cat_result, numel, BLOCK=BLOCK)
        return equal_result, cat_result
