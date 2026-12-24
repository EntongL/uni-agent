import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(X, OUT,
                   n_inner, n_dim,
                   BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * n_dim * n_inner

    running = tl.zeros((1,), dtype=tl.float32)
    offs = tl.arange(0, BLOCK)
    for start in range(0, n_dim, BLOCK):
        mask = (start + offs) < n_dim
        ptrs = base + (start + offs) * n_inner
        x = tl.load(X + ptrs, mask=mask, other=0.0).to(tl.float32)
        running += tl.max(x, axis=0)
        tl.store(OUT + ptrs, (running - 1.0).to(OUT.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nd = x.dim()
        dim = self.dim % nd
        n_inner = int(x.shape[dim + 1:].numel()) if dim + 1 < nd else 1
        n_dim = int(x.shape[dim])
        n_rows = int(x.numel() // n_dim)
        out = torch.empty_like(x, dtype=self.dtype)

        if n_rows == 0:
            return out
        grid = (n_rows,)
        _cumsum_kernel[grid](x, out, n_inner, n_dim, BLOCK=128)
        return out
