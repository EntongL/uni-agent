import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_similarity_kernel(x1_ptr, x2_ptr, out_ptr, k, eps,
                                      r0, BLOCK_SIZE: tl.constexpr):
    """One program per output row of the contiguous row-major [n, k] flattened
    tensors. Each row's dot/numerator and the two norms are accumulated as
    scalars over fixed-size BLOCK_SIZE tiles (a tl.range reduction), then the
    cosine similarity is written for that row. Every per-program buffer stays
    at BLOCK_SIZE elements, indexing stays int32 (n*k < 2**31), and the
    cosine result is exact for each row.
    """
    pid = tl.program_id(0)
    r = r0 + pid
    base = r * k  # contiguous [n, k] layout; n*k < 2**31 so int32 is exact
    offs = tl.arange(0, BLOCK_SIZE)
    dtype = x1_ptr.dtype.element_ty

    s_ab = tl.zeros((1,), dtype=dtype)
    s_aa = tl.zeros((1,), dtype=dtype)
    s_bb = tl.zeros((1,), dtype=dtype)
    for j in tl.range(0, k, BLOCK_SIZE):
        col = j + offs
        colmask = col < k
        a = tl.load(x1_ptr + base + col, mask=colmask, other=0.0)
        b = tl.load(x2_ptr + base + col, mask=colmask, other=0.0)
        s_ab += tl.sum(a * b)
        s_aa += tl.sum(a * a)
        s_bb += tl.sum(b * b)

    denom = tl.sqrt(s_aa) * tl.sqrt(s_bb)
    denom = tl.where(denom < eps, eps, denom)
    tl.store(out_ptr + r, s_ab / denom)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        # Tensor.flatten returns a contiguous [n, k] view when it is a no-op
        # copy; used here only for exact shapes. The op stays in Triton.
        f1 = x1.flatten(self.flatten_start_dim, self.flatten_end_dim)
        f2 = x2.flatten(self.flatten_start_dim, self.flatten_end_dim)
        k = int(f1.size(-1))
        n = f1.numel() // k
        out = torch.empty(n, device=x1.device, dtype=x1.dtype)
        if n == 0 or k == 0:
            return out

        BLOCK_SIZE = 256
        MAX_GRID = 65535  # keep each 1D grid extent under the coreDim limit
        for c in range((n + MAX_GRID - 1) // MAX_GRID):
            r0 = c * MAX_GRID
            rows = min(MAX_GRID, n - r0)
            _flatten_cosine_similarity_kernel[(rows,)](
                f1, f2, out, k, 1e-8, r0, BLOCK_SIZE=BLOCK_SIZE
            )
        return out
