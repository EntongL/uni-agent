import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_similarity_kernel(x1_ptr, x2_ptr, out_ptr, k, eps,
                                      r0, rows, BLOCK_SIZE: tl.constexpr):
    """One program per output row. The row is length-k (the flattened trailing
    dims) and is reduced with a fixed-size tiling loop so no single register
    vector grows with k. Each program owns exactly one output row, so the
    cosine similarity is exact regardless of how the batch is chunked.
    """
    pid = tl.program_id(0)
    r = r0 + pid
    base = r.to(tl.int64) * k
    offs = tl.arange(0, BLOCK_SIZE)
    dot = tl.zeros((BLOCK_SIZE,), dtype=x1_ptr.dtype.element_ty)
    na = tl.zeros((BLOCK_SIZE,), dtype=x1_ptr.dtype.element_ty)
    nb = tl.zeros((BLOCK_SIZE,), dtype=x1_ptr.dtype.element_ty)
    for off in tl.range(0, k, BLOCK_SIZE):
        m = (off + offs) < k
        a = tl.load(x1_ptr + base + off + offs, mask=m, other=0.0)
        b = tl.load(x2_ptr + base + off + offs, mask=m, other=0.0)
        dot += a * b
        na += a * a
        nb += b * b
    dot = tl.sum(dot)
    na = tl.sum(na)
    nb = tl.sum(nb)
    denom = tl.sqrt(na) * tl.sqrt(nb)
    denom = tl.where(denom < eps, eps, denom)
    tl.store(out_ptr + r, dot / denom)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        # torch.flatten returns a contiguous [n, k] view when it is a no-op
        # copy; it is used only to obtain the exact row count n and length k
        # that match the contiguous memory layout the kernel indexes.
        f1 = F.flatten(x1, self.flatten_start_dim, self.flatten_end_dim)
        f2 = F.flatten(x2, self.flatten_start_dim, self.flatten_end_dim)
        k = int(f1.size(-1))
        n = f1.numel() // k
        out = torch.empty(n, device=x1.device, dtype=x1.dtype)
        if n == 0 or k == 0:
            return out

        # Fixed tile size chosen to stay well under the NPU unified-buffer
        # limit (~49152 fp32 elements) and far under the 65535 program limit.
        BLOCK_SIZE = 4096
        MAX_GRID = 65535
        nchunk = (n + MAX_GRID - 1) // MAX_GRID
        for c in range(nchunk):
            r0 = c * MAX_GRID
            rows = min(MAX_GRID, n - r0)
            _flatten_cosine_similarity_kernel[(rows,)](
                f1, f2, out, k, 1e-8, r0, rows, BLOCK_SIZE=BLOCK_SIZE
            )
        return out
