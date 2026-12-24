import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(X, OUT,
                   n_inner, n_dim,
                   BLOCK: tl.constexpr):
    # Inclusive scan over the cumsum dimension. Each program handles one
    # independent (outer, inner) row; the row is a contiguous block of n_dim
    # elements. We accumulate a running carry (a scalar) and, per tile, apply a
    # block-level inclusive scan (tl.cumsum) to the tile values.
    row = tl.program_id(0)
    base = row * n_dim

    running = 0.0
    offs = tl.arange(0, BLOCK)
    for start in range(0, n_dim, BLOCK):
        mask = (start + offs) < n_dim
        x = tl.load(X + base + start + offs, mask=mask, other=0.0).to(tl.float32)
        cs = tl.cumsum(x, axis=0)
        tl.store(OUT + base + start + offs, (cs + running - 1.0).to(OUT.dtype.element_ty), mask=mask)
        running += tl.sum(x, axis=0)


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

        # Flatten to a contiguous buffer so each row is a contiguous n_dim block.
        xf = x.reshape(numel).contiguous()
        of = out.reshape(numel)

        rows = n_outer * n_inner
        if rows > 65535:
            rows = 65535
        grid = (rows,)
        block = triton.next_power_of_2(max(n_dim, 1))
        _cumsum_kernel[grid](xf, of, n_inner, n_dim, BLOCK=block)
        return out
