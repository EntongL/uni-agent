import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_add_kernel(
    weight_ptr,          # embedding weight [E, D]
    indices_ptr,         # indices [S]  (int64)
    add_value_ptr,       # add_value [D]
    out_ptr,             # output [S, D]
    S,
    E,
    D,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    s_mask = offs_s < S

    idx = tl.load(indices_ptr + offs_s, mask=s_mask, other=0)

    base = weight_ptr + idx[:, None] * D + offs_d[None, :]
    vals = tl.load(base, mask=s_mask[:, None], other=0.0)

    av = tl.load(add_value_ptr + offs_d)
    vals = vals + av[None, :]

    out_base = out_ptr + offs_s[:, None] * D + offs_d[None, :]
    tl.store(out_base, vals, mask=s_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        B, L, D = x.shape
        S = B * L

        out = torch.empty((B, L, D), device=x.device, dtype=x.dtype)
        out_flat = out.view(S, D)

        BLOCK_D = 128
        BLOCK_S = 16
        grid = (triton.cdiv(S, BLOCK_S), triton.cdiv(D, BLOCK_D))
        _embed_add_kernel[grid](
            self.embedding.weight,
            indices,
            self.add_value,
            out_flat,
            S,
            self.embedding.num_embeddings,
            D,
            BLOCK_S=BLOCK_S,
            BLOCK_D=BLOCK_D,
        )
        return out
