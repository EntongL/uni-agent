import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(embed_ptr, idx_ptr, out_ptr,
                           M, N,
                           BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    row = tl.load(idx_ptr + pid_m)
    base = row.to(tl.int64) * N
    val = tl.load(embed_ptr + base + offs_n, mask=n_mask, other=0.0)
    val = tl.abs(val)
    tl.store(out_ptr + pid_m * N + offs_n, val, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        emb = self.embedding.weight
        x = x.reshape(-1)
        M = x.shape[0]
        N = emb.shape[1]
        out = torch.empty((M, N), dtype=emb.dtype, device=emb.device)

        BLOCK_N = triton.next_power_of_2(N)
        grid = (M, triton.cdiv(N, BLOCK_N))
        _embedding_abs_kernel[grid](emb, x, out, M, N, BLOCK_N=BLOCK_N)
        return out
