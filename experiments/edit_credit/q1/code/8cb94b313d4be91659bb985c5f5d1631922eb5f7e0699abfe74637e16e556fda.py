import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(X, OUT,
                   dim,
                   n_outer, n_inner, n_dim,
                   BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // n_inner
    col = pid % n_inner
    base = row * n_dim * n_inner + col

    running = 0.0
    offs = tl.arange(0, BLOCK)
    for start in range(0, n_dim, BLOCK):
        mask = (start + offs) < n_dim
        ptrs = base + (start + offs) * n_inner
        x = tl.load(X + ptrs, mask=mask, other=0.0).to(tl.float32)
        running += tl.sum(x, axis=0)
        tl.store(OUT + ptrs, (running - 1.0).to(OUT.dtype.element_ty), mask=mask)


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

        n_rows = n_outer * n_inner
        if n_rows == 0:
            return out
        grid = (n_rows,)
        _cumsum_kernel[grid](x, out, dim, n_outer, n_inner, n_dim, BLOCK=128)
        return out
