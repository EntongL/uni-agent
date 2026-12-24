import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_sigmoid_kernel(idx_ptr, weight_ptr, out_ptr, E,
                        M, N, BLK_M, BLK_N,
                        num_m_blocks,
                        NUM_PROGS: tl.constexpr):
    pid = tl.program_id(0)
    m_start = pid % num_m_blocks
    n_start = (pid // num_m_blocks) * BLK_N

    offs_m = m_start * BLK_M + tl.arange(0, BLK_M)
    offs_n = n_start + tl.arange(0, BLK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    idx = tl.load(idx_ptr + offs_m * N + offs_n, mask=mask, other=0)
    base = idx[:, None] * E + offs_n[None, :]
    vals = tl.load(weight_ptr + base, mask=mask, other=0.0)
    out = tl.sigmoid(vals)
    tl.store(out_ptr + offs_m * E + offs_n, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_shape = input_shape

    def forward(self, x):
        weight = self.embedding.weight
        M, N = x.shape
        E = weight.shape[1]
        out = torch.empty((M, E), device=x.device, dtype=weight.dtype)

        BLK_M = 8
        BLK_N = 128
        num_m_blocks = triton.cdiv(M, BLK_M)
        num_n_blocks = triton.cdiv(E, BLK_N)
        grid = (num_m_blocks * num_n_blocks,)
        _emb_sigmoid_kernel[grid](x, weight, out, E, M, N, BLK_M, BLK_N,
                                  num_m_blocks, grid[0])
        return out
