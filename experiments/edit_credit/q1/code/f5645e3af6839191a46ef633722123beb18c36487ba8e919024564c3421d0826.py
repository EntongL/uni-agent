import torch
import triton
import triton.language as tl


@triton.jit
def _equal_kernel(X1, X2, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(X1 + offs, mask=mask, other=0.0)
    b = tl.load(X2 + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, (a == b).to(tl.int32), mask=mask)


@triton.jit
def _cat_kernel(X1, X2, OUT, N1, N2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N1 + N2
    mask = offs < total
    from1 = offs < N1
    v1 = tl.load(X1 + offs, mask=from1 & mask, other=0.0)
    v2 = tl.load(X2 + (offs - N1), mask=(~from1) & mask, other=0.0)
    tl.store(OUT + offs, tl.where(from1, v1, v2), mask=mask)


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

        equal_flat = torch.empty(x1.shape, dtype=torch.int32, device=x1.device)
        BLOCK = 256
        grid_eq = (triton.cdiv(n1, BLOCK),)
        _equal_kernel[grid_eq](x1, x2, equal_flat, n1, BLOCK=BLOCK)
        equal_result = bool(equal_flat.reshape(-1).sum() == n1)

        cat_result = torch.empty(n1 + n2, dtype=x1.dtype, device=x1.device)
        grid_cat = (triton.cdiv(n1 + n2, BLOCK),)
        _cat_kernel[grid_cat](x1, x2, cat_result, n1, n2, BLOCK=BLOCK)

        return equal_result, cat_result
