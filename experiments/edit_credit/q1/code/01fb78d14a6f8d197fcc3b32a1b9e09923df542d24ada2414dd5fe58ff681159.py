import torch
import triton
import triton.language as tl


@triton.jit
def _equal_cat_kernel(x1, x2, cat_out, equal_out, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = 2 * numel
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    in_first = offs < numel
    a = tl.load(x1 + offs, mask=mask & in_first, other=0.0)
    b = tl.load(x2 + (offs - numel), mask=mask & (~in_first), other=0.0)
    tl.store(cat_out + offs, tl.where(in_first, a, b), mask=mask)
    if pid == 0:
        eq_offs = tl.arange(0, BLOCK)
        eq_mask = eq_offs < numel
        e1 = tl.load(x1 + eq_offs, mask=eq_mask, other=0.0)
        e2 = tl.load(x2 + eq_offs, mask=eq_mask, other=0.0)
        tl.store(equal_out, (e1 == e2).to(tl.int1, bitcast=False), mask=eq_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        numel = x1.numel()
        cat_result = torch.empty((2 * numel,), dtype=x1.dtype, device=x1.device)
        equal_result = torch.empty((numel,), dtype=torch.bool, device=x1.device)
        BLOCK = 256
        _equal_cat_kernel[(triton.cdiv(2 * numel, BLOCK),)](
            x1, x2, cat_result, equal_result, numel, BLOCK=BLOCK
        )
        return equal_result, cat_result
