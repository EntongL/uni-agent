import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    clamp_min,
    clamp_max,
    E,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    v = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    # Match torch.long (C++ cast): truncate toward zero. For |v| < 0.5 this is 0,
    # +0.5 -> 0, and the dense -0.5 boundary -> 0 as well (row 0).
    idx = v.to(tl.int32)

    e_offs = tl.arange(0, BLOCK_E)
    w = tl.load(w_ptr + idx[:, None] * E + e_offs[None, :])
    tl.store(out_ptr + offs[:, None] * E + e_offs[None, :], w)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        N = x.numel()
        E = self.embedding_dim
        out = torch.empty((N, E), device=x.device, dtype=weight.dtype)

        BLOCK_SIZE = 128
        BLOCK_E = triton.next_power_of_2(E)
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _clamp_embedding_kernel[grid](
            x,
            weight,
            out,
            self.clamp_min,
            self.clamp_max,
            E,
            BLOCK_SIZE=BLOCK_SIZE,
            BLOCK_E=BLOCK_E,
        )
        return out.reshape(x.shape + (E,))
