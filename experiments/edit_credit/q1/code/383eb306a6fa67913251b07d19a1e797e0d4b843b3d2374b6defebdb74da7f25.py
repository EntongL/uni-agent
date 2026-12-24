import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(X, OUT,
                   n_outer, n_inner, n_dim,
                   BLOCK: tl.constexpr):
    # Each program computes one output element.
    # row/col identify the (outer, inner) position; k is the cumsum index.
    pid = tl.program_id(0)
    row = pid // n_inner
    col = pid % n_inner
    k = pid % n_dim

    base = row * n_dim * n_inner + col
    # offs runs 0..n_dim-1; element j lives at base + j*n_inner.
    offs = tl.arange(0, BLOCK)
    mask = offs < n_dim
    x = tl.load(X + base + offs * n_inner, mask=mask, other=0.0).to(tl.float32)

    # keep[j] = 1 if j <= k (prefix up to and including k), else 0.
    keep = offs <= k
    val = tl.sum(tl.where(keep, x, 0.0), axis=0)
    tl.store(OUT + base + k * n_inner, (val - 1.0).to(OUT.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nd = x.dim()
        dim = self.dim % nd
        n_outer = int(x.shape[:dim].numel()) if dim > 0 else 1
        n_inner = int(x.shape[dim + 1:].numel()) if dim + 1 < nd else 1
        n_dim = int(x.shape[dim])
        out = torch.empty_like(x, dtype=self.dtype)

        numel = x.numel()
        if numel == 0:
            return out

        block = triton.next_power_of_2(max(n_dim, 1))
        grid = (numel,)
        _cumsum_kernel[grid](x, out, n_outer, n_inner, n_dim, BLOCK=block)
        return out
