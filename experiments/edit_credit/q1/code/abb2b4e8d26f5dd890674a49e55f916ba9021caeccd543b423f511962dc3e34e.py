import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_similarity_kernel(x1_ptr, x2_ptr, out_ptr, k, eps,
                                      r0, rows, BLOCK_SIZE: tl.constexpr):
    """One program per output row. Each program owns a single output row r
    (row-major flattened [n, k]) and reduces the full length-k dot/norms for
    that row, so the cosine similarity is exact regardless of row splitting.
    """
    pid = tl.program_id(0)
    r = r0 + pid
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < k
    base = r.to(tl.int64) * k
    a = tl.load(x1_ptr + base + offs, mask=m, other=0.0)
    b = tl.load(x2_ptr + base + offs, mask=m, other=0.0)
    dot = tl.sum(a * b)
    na = tl.sum(a * a)
    nb = tl.sum(b * b)
    denom = tl.sqrt(na) * tl.sqrt(nb)
    denom = tl.where(denom < eps, eps, denom)
    tl.store(out_ptr + r, dot / denom)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        nd = x1.dim()
        s = self.flatten_start_dim
        e = self.flatten_end_dim
        if s < 0:
            s = s + nd
        if e < 0:
            e = e + nd
        # Number of output rows = numel of the leading (pre-flatten) dims.
        n = 1
        for i in range(0, s):
            n = n * int(x1.size(i))
        out = torch.empty(n, device=x1.device, dtype=x1.dtype)
        if n == 0:
            return out
        numel = torch.numel(x1)
        k = numel // n  # numel of the flattened trailing dims
        if k == 0:
            return out

        # Keep the flattened tensors contiguous so the row-major [n, k] view
        # that the kernel indexes matches the underlying memory layout.
        xf1 = x1.reshape(n, k)
        xf2 = x2.reshape(n, k)

        BLOCK_SIZE = max(triton.next_power_of_2(k), 16)
        # Launch at most 65535 programs (a larger 1D grid extent is rejected
        # by the backend as an invalid coreDim); split the batch into equal
        # chunks and relaunch. Each chunk keeps the per-row full-k reduction.
        MAX_GRID = 65535
        nchunk = (n + MAX_GRID - 1) // MAX_GRID
        for c in range(nchunk):
            r0 = c * MAX_GRID
            rows = min(MAX_GRID, n - r0)
            _flatten_cosine_similarity_kernel[(rows,)](
                xf1, xf2, out, k, 1e-8, r0, rows, BLOCK_SIZE=BLOCK_SIZE
            )
        return out
