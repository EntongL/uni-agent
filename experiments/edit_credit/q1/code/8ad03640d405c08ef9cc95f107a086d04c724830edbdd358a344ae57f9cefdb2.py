import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(
    indices_ptr,
    weight_ptr,
    add_ptr,
    out_ptr,
    B,
    S,
    D,
    BLOCK_B: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)

    b_offs = tl.arange(0, BLOCK_B)
    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    s_mask = s_offs < S
    d_mask = d_offs < D

    # gather embedding rows for every (b, s) in this s-tile
    idx = tl.load(indices_ptr + b_offs[:, None] * S + s_offs[None, :],
                  mask=s_mask[None, :], other=0)
    idx = tl.reshape(idx, (BLOCK_B * BLOCK_S,))
    row = tl.arange(0, BLOCK_B * BLOCK_S)
    rm = (row // BLOCK_S) < S
    w = tl.load(weight_ptr + idx * D + d_offs[None, :], mask=rm[:, None] & d_mask[None, :])
    add = tl.load(add_ptr + d_offs)
    w = tl.reshape(w, (BLOCK_B, BLOCK_S, BLOCK_D))
    out = w + add[None, None, :]

    out_ptrs = out_ptr + (b_offs[:, None, None] * S + s_offs[None, :, None]) * D + d_offs[None, None, :]
    tl.store(out_ptrs, out, mask=(s_mask[None, :, None] & d_mask[None, None, :]))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        B, S = indices.shape
        D = self.embedding.weight.shape[1]
        out = torch.empty((B, S, D), device=x.device, dtype=self.embedding.weight.dtype)

        BLOCK_B = 16
        BLOCK_S = 16
        BLOCK_D = 32
        grid = (triton.cdiv(S, BLOCK_S), triton.cdiv(D, BLOCK_D))
        _embedding_add_kernel[grid](
            indices,
            self.embedding.weight,
            self.add_value,
            out,
            B,
            S,
            D,
            BLOCK_B=BLOCK_B,
            BLOCK_S=BLOCK_S,
            BLOCK_D=BLOCK_D,
        )
        return out
