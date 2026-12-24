import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(X, OUT,
                   n_inner, n_dim,
                   BLOCK: tl.constexpr):
    # Row-parallel: each program handles one independent (outer, inner) row and
    # loops over the cumsum dimension. For element j it recomputes
    # sum_{k<=j} x[k] with a self-contained masked reduction (no cross-iteration
    # register state carried across the loop).
    row = tl.program_id(0)
    base = row * n_dim * n_inner

    offs = tl.arange(0, BLOCK)
    x = tl.load(X + base + offs * n_inner, mask=offs < n_dim, other=0.0).to(tl.float32)

    for j in range(0, n_dim, tl.num_programs(0)):
        val = tl.sum(tl.where(offs <= j, x, 0.0), axis=0)
        tl.store(OUT + base + j * n_inner, (val - 1.0).to(OUT.dtype.element_ty))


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

        xf = x.reshape(numel).contiguous()
        of = out.reshape(numel)

        rows = n_outer * n_inner
        if rows > 65535:
            rows = 65535
        grid = (rows,)
        block = triton.next_power_of_2(max(n_dim, 1))
        _cumsum_kernel[grid](xf, of, n_inner, n_dim, BLOCK=block)
        return out
