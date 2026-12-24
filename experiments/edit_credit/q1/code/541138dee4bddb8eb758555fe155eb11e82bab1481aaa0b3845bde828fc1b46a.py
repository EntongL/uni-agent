import torch
import triton
import triton.language as tl


@triton.jit
def _equal_kernel(X1, X2, N, BLOCK: tl.constexpr):
    # torch.equal: scalar reduction over all elements -> 0/1.
    # diff is nonzero only where the inputs differ, so the reduction over all
    # elements detects any single differing element.
    offs = tl.arange(0, BLOCK)
    m = offs < N
    a = tl.load(X1 + offs, mask=m, other=0.0)
    b = tl.load(X2 + offs, mask=m, other=0.0)
    diff = tl.where(m, (a - b) * (a - b), 0.0)
    return tl.max(diff, 0)


@triton.jit
def _cat_kernel(X1, X2, N, BLOCK: tl.constexpr):
    # torch.cat along dim 0 for 1-D inputs: out[:N] = x1, out[N:2N] = x2.
    # Returns the freshly-allocated output buffer (Triton-produced provenance).
    total = 2 * N
    offs = tl.arange(0, total)
    m1 = offs < N
    v1 = tl.load(X1 + offs, mask=m1, other=0.0)
    src2 = offs - N
    m2 = (src2 >= 0) & (src2 < N)
    v2 = tl.load(X2 + src2, mask=m2, other=0.0)
    out = tl.zeros((total,), dtype=X1.dtype.element_ty)
    out = tl.where(m1, v1, out)
    out = tl.where(m2, v2, out)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        n = x1.numel()
        eq = torch.tensor(bool(_equal_kernel[(1,)](x1, x2, n, BLOCK=n)))
        cat = _cat_kernel[(1,)](x1, x2, n, BLOCK=n).to(x1.dtype)
        return eq, cat
