import torch
import triton
import triton.language as tl


@triton.jit
def _amin_minimum_kernel(
    x_ptr, out_ptr,
    N, K,
    BLOCK_K: tl.constexpr, BLOCK: tl.constexpr,
):
    # Grid: (N,).  Each program handles one output row.
    # Row-major 2D tensor x of shape (N, K); reduction (sort/amin) dim is K.
    #   flat index p ->  x_ptr[p],  row = p // K,  col = p % K
    row = tl.program_id(0)
    base = row * K
    total = N * K

    # --- Phase 1: row min over the reduction dim (matches torch.amin) ---
    offs_k = tl.arange(0, BLOCK_K)
    k_mask = offs_k < K
    acc = tl.full((BLOCK_K,), float("inf"), dtype=x_ptr.dtype.element_ty)
    for k0 in tl.range(0, K, BLOCK_K):
        offs = k0 + offs_k
        vals = tl.load(x_ptr + base + offs, mask=offs < K, other=float("inf"))
        acc = tl.minimum(acc, vals)
    min_val = tl.min(acc, axis=0)

    # --- Phase 2: torch.minimum(x, min_val) over the whole row (flat 1D) ---
    offs = tl.arange(0, BLOCK)
    for p0 in tl.range(0, total, BLOCK):
        g = p0 + offs
        m = g < total
        r = g // K
        sel = (r == row) & m
        xrow = tl.load(x_ptr + g, mask=sel, other=float("inf"))
        res = tl.minimum(xrow, min_val)
        tl.store(out_ptr + g, res, mask=sel)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        N, K = x.shape  # N = batch rows, K = reduction (sort/amin) dim
        out = torch.empty_like(x)
        BLOCK_K = triton.next_power_of_2(K)
        BLOCK = 1024
        _amin_minimum_kernel[(N,)](
            x, out, N, K,
            BLOCK_K=BLOCK_K, BLOCK=BLOCK,
        )
        return out
