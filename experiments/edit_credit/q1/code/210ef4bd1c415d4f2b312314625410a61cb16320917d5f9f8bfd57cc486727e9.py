import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(
    x_ptr, w_ptr, out_ptr,
    clamp_min, clamp_max,
    num_embeddings, embedding_dim,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    # load the scalar index
    x_val = tl.load(x_ptr + row)
    # clamp
    idx = tl.minimum(tl.maximum(x_val, clamp_min), clamp_max)
    idx = idx.to(tl.int32)
    # gather embedding row
    cols = tl.arange(0, BLOCK)
    mask = cols < embedding_dim
    vals = tl.load(w_ptr + idx * embedding_dim + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        out = torch.empty(
            (x.shape[0], self.embedding_dim),
            device=x.device, dtype=self.embedding.weight.dtype,
        )
        BLOCK = 64
        grid = (x.shape[0],)
        _clamp_embedding_kernel[grid](
            x, self.embedding.weight, out,
            self.clamp_min, self.clamp_max,
            self.num_embeddings, self.embedding_dim,
            BLOCK=BLOCK,
        )
        return out
