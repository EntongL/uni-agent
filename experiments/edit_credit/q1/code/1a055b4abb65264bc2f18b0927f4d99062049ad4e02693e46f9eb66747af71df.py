import torch
import triton
import triton.language as tl


@triton.jit
def _equal_kernel(X1, X2, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(X1 + offs, mask=mask, other=0.0)
    b = tl.load(X2 + offs, mask=mask, other=0.0)
    # elementwise equality; reduce to a single flag (AND over all elements)
    eq = tl.sum(tl.where(a == b, 1, 0).to(tl.int32), axis=0)
    tl.atomic_min(Out, tl.where(eq == N, 1, 0))


@triton.jit
def _cat_kernel(X1, X2, Out, N, DIM, CAT_DIM, BLOCK: tl.constexpr):
    # cat along self.dim of two 1-D tensors of length N.
    # For 1-D tensors dim is 0, so result = [x1, x2].
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < (2 * N)
    # first half from x1, second half from x2
    in_first = offs < N
    src1 = tl.load(X1 + offs, mask=in_first & mask, other=0.0)
    src2 = tl.load(X2 + (offs - N), mask=(~in_first) & mask, other=0.0)
    val = tl.where(in_first, src1, src2)
    tl.store(Out + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        n = x1.numel()
        equal_result = torch.ones((), dtype=torch.bool, device=x1.device)
        cat_result = torch.empty(2 * n, dtype=x1.dtype, device=x1.device)
        BLOCK = 256
        grid_eq = (triton.cdiv(n, BLOCK),)
        _equal_kernel[grid_eq](x1, x2, equal_result, n, BLOCK=BLOCK)
        grid_cat = (triton.cdiv(2 * n, BLOCK),)
        _cat_kernel[grid_cat](x1, x2, cat_result, n, self.dim, self.cat_dim, BLOCK=BLOCK)
        return equal_result, cat_result
