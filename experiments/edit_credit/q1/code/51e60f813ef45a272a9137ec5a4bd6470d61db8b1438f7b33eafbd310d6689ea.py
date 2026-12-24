import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _emb_add_kernel(
    weight_ptr,
    indices_ptr,
    add_value_ptr,
    out_ptr,
    B, S, E,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid // S
    j = pid % S
    idx = tl.load(indices_ptr + i * S + j)
    offs = tl.arange(0, BLOCK_E)
    w = tl.load(weight_ptr + idx * E + offs)
    a = tl.load(add_value_ptr + offs)
    tl.store(out_ptr + pid * E + offs, w + a)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))
        self.E = embedding_dim

    def forward(self, x, indices):
        B, S = indices.shape
        E = self.E
        BLOCK_E = triton.next_power_of_2(E)
        out = torch.empty((B, S, E), device=indices.device, dtype=self.add_value.dtype)
        _emb_add_kernel[(B * S,)](
            self.embedding.weight, indices, self.add_value, out,
            B, S, E, BLOCK_E=BLOCK_E,
        )
        return out
