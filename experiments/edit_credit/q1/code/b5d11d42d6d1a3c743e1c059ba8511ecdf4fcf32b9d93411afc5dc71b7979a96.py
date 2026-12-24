import torch
import triton
import triton.language as tl


@triton.jit
def _equal_kernel(x1, x2, out, n_elements, BLOCK: tl.constexpr):
    for base in range(0, n_elements, tl.num_programs(0) * BLOCK):
        offs = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        a = tl.load(x1 + offs, mask=mask)
        b = tl.load(x2 + offs, mask=mask)
        tl.store(out + offs, (a == b).to(out.dtype.element_ty), mask=mask)


@triton.jit
def _cat_kernel(x1, x2, out, n1, n2, BLOCK: tl.constexpr):
    total = n1 + n2
    for base in range(0, total, tl.num_programs(0) * BLOCK):
        offs = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        first = offs < n1
        a = tl.load(x1 + offs, mask=first)
        b = tl.load(x2 + (offs - n1), mask=~first)
        tl.store(out + offs, tl.where(first, a, b), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        device = x1.device
        x1c = x1.contiguous()
        x2c = x2.contiguous()
        n1 = x1c.numel()
        n2 = x2c.numel()
        total = n1 + n2
        equal_result = torch.empty(x1c.shape, dtype=torch.bool, device=device)
        cat_result = torch.empty(total, dtype=x1c.dtype, device=device)
        _equal_kernel[(256,)](x1c, x2c, equal_result, n1, BLOCK=32)
        _cat_kernel[(256,)](x1c, x2c, cat_result, n1, n2, BLOCK=32)
        return equal_result, cat_result
