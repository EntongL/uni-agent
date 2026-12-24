import torch
import triton
import triton.language as tl


@triton.jit
def _cat_kernel(X1, X2, CatOut, N1, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    n2 = tl.num_programs(0) * BLOCK - N1
    # first half from x1
    m1 = offs < N1
    v1 = tl.load(X1 + offs, mask=m1, other=0.0)
    tl.store(CatOut + offs, v1, mask=m1)
    # second half from x2
    m2 = (offs >= N1) & (offs < N1 + n2)
    v2 = tl.load(X2 + (offs - N1), mask=m2, other=0.0)
    tl.store(CatOut + offs, v2, mask=m2)


@triton.jit
def _equal_kernel(X1, X2, EqOut, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(X1 + offs, mask=mask, other=0.0)
    b = tl.load(X2 + offs, mask=mask, other=0.0)
    tl.store(EqOut + offs, (a == b).to(tl.int8), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        n1 = x1.numel()
        n2 = x2.numel()
        total = n1 + n2
        n = min(n1, n2)
        cat_out = torch.empty(total, dtype=x1.dtype, device=x1.device)
        eq_out = torch.empty(n, dtype=torch.bool, device=x1.device)
        BLOCK = 256
        cat_grid = (triton.cdiv(total, BLOCK),)
        eq_grid = (triton.cdiv(n, BLOCK),)
        _cat_kernel[cat_grid](x1, x2, cat_out, n1, BLOCK=BLOCK)
        _equal_kernel[eq_grid](x1, x2, eq_out, n, BLOCK=BLOCK)
        return eq_out, cat_out
