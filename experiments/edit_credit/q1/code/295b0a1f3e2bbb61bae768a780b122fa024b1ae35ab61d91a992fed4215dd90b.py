import torch
import triton
import triton.language as tl


@triton.jit
def _amin_minimum_kernel(
    x_ptr, out_ptr,
    N, K,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Grid: (N,).  Each program handles one output row.
    # Row layout: [0, K) is the reduction (sort/amin) dim, [0, N) is batch dim.
    #   x[i, j]  ->  x_ptr[i * K + j]
    row = tl.program_id(0)
    base = row * K

    # --- Phase 1: row min over the reduction dim (matches torch.amin) ---
    offs_k = tl.arange(0, BLOCK_K)
    k_mask = offs_k < K
    acc = tl.full((BLOCK_K,), float("inf"), dtype=x_ptr.dtype.element_ty)
    for k0 in tl.range(0, K, BLOCK_K):
        offs = k0 + offs_k
        vals = tl.load(x_ptr + base + offs, mask=offs < K, other=float("inf"))
        acc = tl.minimum(acc, vals)
    min_val = tl.min(acc, axis=0)

    # --- Phase 2: torch.minimum(x, min_val) over the row (matches reference) ---
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    for n0 in tl.range(0, N, BLOCK_N):
        offs = n0 + offs_n
        idx = offs * K + base
        xrow = tl.load(x_ptr + idx, mask=n_mask[:, None] & k_mask[None, :], other=float("inf"))
        res = tl.minimum(xrow, min_val)
        tl.store(out_ptr + idx, res, mask=n_mask[:, None] & k_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        N, K = x.shape  # N = batch rows, K = reduction (sort/amin) dim
        out = torch.empty_like(x)
        BLOCK_K = triton.next_power_of_2(K)
        BLOCK_N = 8
        _amin_minimum_kernel[(N,)](
            x, out, N, K,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
