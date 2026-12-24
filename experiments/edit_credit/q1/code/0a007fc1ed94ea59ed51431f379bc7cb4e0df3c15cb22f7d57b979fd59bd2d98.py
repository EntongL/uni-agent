import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embed_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    N,          # number of elements in x (x.numel())
    MIN_V,
    MAX_V,
    E: tl.constexpr,   # embedding_dim
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # clamp then cast to a non-negative embedding index (matches reference
    # semantics: torch.clamp(x, min, max).long() for values in [-0.5, 0.5])
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, MIN_V), MAX_V)
    idx = x.to(tl.int64)

    # gather embedding rows: out[i, j] = w[idx[i], j]
    j = tl.arange(0, E)
    w = tl.load(w_ptr + idx[:, None] * E + j[None, :], mask=mask[:, None])
    tl.store(out_ptr + offs[:, None] * E + j[None, :], w, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # initialize the embedding table exactly like nn.Embedding
        self.register_buffer(
            "weight",
            torch.empty(num_embeddings, embedding_dim, dtype=torch.float32).normal_(),
        )

    def forward(self, x):
        shape = x.shape
        N = x.numel()
        E = self.embedding_dim
        flat = x.reshape(-1)
        out = torch.empty((N, E), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _clamp_embed_kernel[grid](
            flat,
            self.weight,
            out,
            N,
            float(self.clamp_min),
            float(self.clamp_max),
            E=E,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(shape[0], -1, E)


clamp_min = -0.5
clamp_max = 0.5
num_embeddings = 10
embedding_dim = 50


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [clamp_min, clamp_max, num_embeddings, embedding_dim]
