import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_max_kernel(x_ptr, y_ptr, sim_ptr, out_ptr,
                                  n_rows, dim,
                                  BLOCK_DIM: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    pid = tl.program_id(1)
    # Phase 1: one program per row; compute this row's cosine similarity.
    # Uses the same 1e-8 epsilon as torch F.cosine_similarity so near-zero
    # norms do not overflow to inf (matching the reference output).
    if row < n_rows:
        offs = tl.arange(0, BLOCK_DIM)
        mask = offs < dim
        x = tl.load(x_ptr + row * dim + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + row * dim + offs, mask=mask, other=0.0)
        num = tl.sum(x * y, axis=0)
        nx = tl.sqrt(tl.sum(x * x, axis=0))
        ny = tl.sqrt(tl.sum(y * y, axis=0))
        den = tl.maximum(nx * ny, 1e-8)
        sim = num / den
        tl.store(sim_ptr + row, sim)
    # Phase 2: grid-stride loop reducing the similarity vector to its max.
    acc = float('-inf')
    j = pid * BLOCK
    while j < n_rows:
        joffs = j + tl.arange(0, BLOCK)
        jmask = joffs < n_rows
        vals = tl.load(sim_ptr + joffs, mask=jmask, other=float('-inf'))
        acc = tl.maximum(acc, tl.max(vals, axis=0))
        j += BLOCK
    tl.store(out_ptr, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n_rows = x.shape[0]
        dim = x.shape[1]
        sim = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        out = torch.empty(1, device=x.device, dtype=torch.float32)
        BLOCK_DIM = triton.next_power_of_2(dim)
        grid = (n_rows, 256)
        _cosine_similarity_max_kernel[grid](
            x, y, sim, out, n_rows, dim,
            BLOCK_DIM=BLOCK_DIM, BLOCK=128, num_warps=4)
        return out[0]
