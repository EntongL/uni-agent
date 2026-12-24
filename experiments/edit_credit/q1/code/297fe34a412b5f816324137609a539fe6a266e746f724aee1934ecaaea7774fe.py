import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT, N: tl.constexpr):
    row = tl.program_id(0)
    cc = tl.arange(0, N)
    ptr = row * N + cc

    x1 = tl.load(X1 + ptr).to(tl.float32)
    x2 = tl.load(X2 + ptr).to(tl.float32)
    d = x1 - x2

    # Row-wise product with a pairwise tree reduction (matches torch.prod's
    # tree-reduction rounding).  No fp64/double casts (unsupported on the
    # BiSheng HIR pipeline) and no sequential fp32 chain (would overflow for
    # ~128 random factors).  Each pairwise multiply halves the value range,
    # so intermediates stay bounded.
    acc = tl.prod(d, axis=0)
    tl.store(OUT + row, acc.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty(M, dtype=x1.dtype, device=x1.device)
        _prod_kernel[(M,)](x1, x2, out, N=N)
        return out
