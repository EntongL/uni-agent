import torch
import triton
import triton.language as tl


@triton.jit
def _equal_kernel(x1, x2, out, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(x1 + offs, mask=mask)
    b = tl.load(x2 + offs, mask=mask)
    tl.store(out + offs, (a == b).to(out.dtype.element_ty), mask=mask)


@triton.jit
def _cat_kernel(x1, x2, out, n1, n2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = n1 + n2
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    from_x1 = offs < n1
    a = tl.load(x1 + offs, mask=mask & from_x1, other=0)
    b = tl.load(x2 + (offs - n1), mask=mask & (~from_x1), other=0)
    tl.store(out + offs, tl.where(from_x1, a, b), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        equal_result = torch.empty((), dtype=torch.bool, device=x1.device)
        n_total = x1.numel() + x2.numel()
        cat_result = torch.empty((n_total,), dtype=x1.dtype, device=x1.device)
        n = x1.numel()
        BLOCK = 128
        grid_eq = (triton.cdiv(n, BLOCK),)
        _equal_kernel[grid_eq](x1, x2, equal_result, n, BLOCK=BLOCK)
        grid_cat = (triton.cdiv(n_total, BLOCK),)
        _cat_kernel[grid_cat](x1, x2, cat_result, x1.numel(), x2.numel(), BLOCK=BLOCK)
        return equal_result, cat_result
