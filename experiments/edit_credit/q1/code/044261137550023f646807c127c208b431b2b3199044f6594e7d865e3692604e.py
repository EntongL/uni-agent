import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(
    x_ptr, w_ptr, out_ptr,
    clamp_min, clamp_max,
    rows, cols, embedding_dim,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    if row >= rows:
        return
    if col >= cols:
        return
    xv = tl.load(x_ptr + row * cols + col)
    xv = tl.minimum(tl.maximum(xv, clamp_min), clamp_max)
    idx = tl.minimum(tl.maximum(xv.to(tl.int32), 0), embedding_dim - 1)
    d = tl.arange(0, BLOCK)
    dmask = d < embedding_dim
    val = tl.load(w_ptr + idx * embedding_dim + d, mask=dmask, other=0.0)
    tl.store(out_ptr + (row * cols + col) * embedding_dim + d, val, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty((rows, cols, self.embedding_dim),
                          dtype=self.embedding.weight.dtype, device=x.device)
        grid = (rows, cols)
        _clamp_embedding_kernel[grid](
            x, self.embedding.weight, out,
            self.clamp_min, self.clamp_max,
            rows, cols, self.embedding_dim,
            BLOCK=triton.next_power_of_2(self.embedding_dim),
        )
        return out
