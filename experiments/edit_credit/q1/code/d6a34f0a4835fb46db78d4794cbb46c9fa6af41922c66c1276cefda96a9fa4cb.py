import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gather_kernel(
    weight_ptr,      # [num_embeddings, D]
    x_ptr,           # [B, S]  weight indices (int64)
    indices_ptr,     # [B, K]  gather positions in [0, S) (int64)
    out_ptr,         # [B, K, D]
    B, S, K, D,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_k = tl.program_id(1)

    idx = tl.load(indices_ptr + pid_b * K + pid_k)   # scalar in [0, S)
    wid = tl.load(x_ptr + pid_b * S + idx)           # scalar weight row

    offs_d = tl.arange(0, BLOCK_D)
    row = tl.load(weight_ptr + wid * D + offs_d)

    tl.store(out_ptr + (pid_b * K + pid_k) * D + offs_d, row)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.index_dim = index_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x, indices):
        weight = self.embedding.weight
        B, S = x.shape
        K = indices.shape[1]
        D = self.embedding_dim

        x = x.contiguous()
        indices = indices.contiguous()
        w = weight.contiguous()

        out = torch.empty((B, K, D), dtype=weight.dtype, device=x.device)

        BLOCK_D = triton.next_power_of_2(D)
        _embed_gather_kernel[(B, K)](
            w, x, indices, out,
            B, S, K, D,
            BLOCK_D=BLOCK_D,
        )
        return out
