import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embed_kernel(
    x_ptr, w_ptr, out_ptr,
    clamp_min, clamp_max,
    num_embeddings, embedding_dim,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = num_embeddings * embedding_dim
    mask = offs < total

    x = tl.load(x_ptr + offs, mask=mask)
    cmin = tl.full((), clamp_min, dtype=tl.float32)
    cmax = tl.full((), clamp_max, dtype=tl.float32)
    c = tl.minimum(tl.maximum(x, cmin), cmax)
    # match torch.Tensor.long() cast: round to nearest, ties to even
    # half = c + 0.5 ; when half is exactly 0.5 (c was an integer) subtract 1
    half = c + 0.5
    r = tl.floor(half) - tl.where(half == 0.5, 1, 0)
    idx = r
    row = idx // embedding_dim
    col = idx % embedding_dim

    widx = row * embedding_dim + col
    val = tl.load(w_ptr + widx, mask=mask)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        w = self.embedding.weight
        out = torch.empty(x.shape + (self.embedding_dim,), dtype=w.dtype, device=x.device)
        BLOCK = 256
        total = x.numel()
        grid = (triton.cdiv(total, BLOCK),)
        _clamp_embed_kernel[grid](
            x, w, out,
            self.clamp_min, self.clamp_max,
            self.num_embeddings, self.embedding_dim,
            BLOCK=BLOCK,
        )
        return out
