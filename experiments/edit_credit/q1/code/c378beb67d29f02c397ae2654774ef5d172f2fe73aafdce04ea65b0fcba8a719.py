import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _emb_add_kernel(weight_ptr, add_ptr, indices_ptr, out_ptr,
                    E, D,
                    BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)

    idx = tl.load(indices_ptr + row)

    d = col * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = d < D

    w = tl.load(weight_ptr + idx * D + d, mask=mask)
    a = tl.load(add_ptr + d, mask=mask)
    r = w + a

    tl.store(out_ptr + row * D + d, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        B = indices.shape[0]
        S = indices.shape[1]
        D = self.embedding_dim

        weight = self.embedding.weight
        add = self.add_value
        idx2d = indices.reshape(-1)
        total = idx2d.shape[0]

        out = torch.empty((total, D), dtype=weight.dtype, device=weight.device)

        BLOCK_D = 128
        if D <= BLOCK_D:
            BLOCK_D = max(16, triton.next_power_of_2(D))

        _emb_add_kernel[(total, D // BLOCK_D)](
            weight, add, idx2d, out,
            self.num_embeddings, D,
            BLOCK_D=BLOCK_D,
        )

        return out.view(B, S, D)
