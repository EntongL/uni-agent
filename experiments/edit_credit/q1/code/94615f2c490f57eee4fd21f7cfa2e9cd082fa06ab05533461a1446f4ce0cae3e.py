import torch
import triton
import triton.language as tl


@triton.jit
def _equal_cat_kernel(x1_ptr, x2_ptr, eq_ptr, cat_ptr, n, BLOCK: tl.constexpr):
    # Pure per-element kernel (no reductions, no atomics).
    # eq_ptr  = elementwise (x1 == x2) as bool, length n.
    # cat_ptr = [x1, x2], length 2*n.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(x1_ptr + offs, mask=mask, other=0.0)
    b = tl.load(x2_ptr + offs, mask=mask, other=0.0)
    tl.store(eq_ptr + offs, (a == b), mask=mask)
    tl.store(cat_ptr + offs, a, mask=mask)
    tl.store(cat_ptr + n + offs, b, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        n = x1.numel()
        eq = torch.empty(n, dtype=torch.bool, device=x1.device)
        cat = torch.empty(2 * n, dtype=x1.dtype, device=x1.device)
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _equal_cat_kernel[grid](x1, x2, eq, cat, n, BLOCK=BLOCK)
        return eq, cat
