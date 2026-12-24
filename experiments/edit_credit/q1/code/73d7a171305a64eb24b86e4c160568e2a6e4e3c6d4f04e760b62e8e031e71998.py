import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(
    weight_ptr, indices_ptr, add_value_ptr, out_ptr,
    S, N, D,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    d = tl.program_id(2) * BLOCK_D

    idx = tl.load(indices_ptr + b * S + s)

    col = d + tl.arange(0, BLOCK_D)
    mask = col < D
    val = tl.load(weight_ptr + idx * D + col, mask=mask)
    bias = tl.load(add_value_ptr + col, mask=mask)
    tl.store(out_ptr + (b * S + s) * D + col, val + bias, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        B, S = indices.shape
        D = self.embedding.weight.shape[1]
        out = torch.empty((B, S, D), device=indices.device, dtype=self.embedding.weight.dtype)
        BLOCK_D = 128
        grid = (B, S, triton.cdiv(D, BLOCK_D))
        _embedding_add_kernel[grid](
            self.embedding.weight, indices, self.add_value, out,
            S, self.embedding.weight.shape[0], D,
            BLOCK_D=BLOCK_D,
        )
        return out
