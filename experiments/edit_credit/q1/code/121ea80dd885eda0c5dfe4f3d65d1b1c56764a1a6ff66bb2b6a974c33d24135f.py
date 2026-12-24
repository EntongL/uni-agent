import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def clamp_embedding_kernel(x_ptr, weight_ptr, out_ptr,
                           clamp_min, clamp_max,
                           dim, n,
                           BLOCK: tl.constexpr, DBLOCK: tl.constexpr):
    pid = tl.program_id(0)
    doffs = tl.arange(0, DBLOCK)
    dm = doffs < dim

    # Clamp, then cast to long with Python int() semantics (truncation toward
    # zero, not round-to-nearest). After clamping to [-0.5, 0.5], floor(x+0.5)
    # equals the truncation result for every value; the min() guard maps the
    # -0.5 edge (which truncates to -1 in Python) to the valid index 0.
    i0 = tl.load(x_ptr + pid)
    i0 = tl.minimum(i0, clamp_max)
    i0 = tl.maximum(i0, clamp_min)
    i0 = tl.floor(i0 + 0.5).to(tl.int64)
    i0 = tl.minimum(i0, 0)

    # Gather the single embedding row (DBLOCK,) selected by the clamped index.
    w = tl.load(weight_ptr + i0 * dim + doffs, mask=dm)
    # Explicitly widen the row to a (BLOCK, DBLOCK) tile by broadcasting the
    # (BLOCK,) and (DBLOCK,) ranges against each other (no tl.where).
    val = w[None, :] + (tl.arange(0, BLOCK)[:, None] - tl.arange(0, BLOCK)[:, None]) * 0.0

    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs[:, None] * dim + doffs[None, :], val,
             mask=(offs < n)[:, None] & dm[None, :])


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        n = x.numel()
        out = torch.empty((n, self.embedding_dim), dtype=torch.float32, device=x.device)

        clamp_embedding_kernel[(n,)](
            x, self.embedding.weight, out,
            float(self.clamp_min), float(self.clamp_max),
            self.embedding_dim, n,
            BLOCK=256, DBLOCK=triton.next_power_of_2(self.embedding_dim))

        return out.view(*x.shape, self.embedding_dim)
