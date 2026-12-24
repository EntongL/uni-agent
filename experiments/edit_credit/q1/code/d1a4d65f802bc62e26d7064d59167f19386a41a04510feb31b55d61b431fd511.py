import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embed_sigmoid_kernel(x_ptr, w_ptr, out_ptr,
                          M, seq_len, embedding_dim,
                          BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_e = tl.program_id(1)

    m0 = pid_m * BLOCK_M
    e0 = pid_e * BLOCK_E

    m_off = m0 + tl.arange(0, BLOCK_M)
    e_off = e0 + tl.arange(0, BLOCK_E)

    m_mask = m_off < M

    idx = tl.load(x_ptr + m_off, mask=m_mask, other=0)

    w_ptrs = w_ptr + idx[:, None] * embedding_dim + e_off[None, :]
    vals = tl.load(w_ptrs, mask=m_mask[:, None], other=0.0)

    vals = tl.sigmoid(vals)

    out_ptrs = out_ptr + m_off[:, None] * embedding_dim + e_off[None, :]
    tl.store(out_ptrs, vals, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_shape = input_shape
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        M = x.numel()
        seq_len = x.shape[-1]
        E = self.embedding_dim

        out = torch.empty((M, E), device=x.device, dtype=weight.dtype)

        BLOCK_M = 8
        BLOCK_E = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(E, BLOCK_E))
        _embed_sigmoid_kernel[grid](
            x, weight, out,
            M, seq_len, E,
            BLOCK_M=BLOCK_M, BLOCK_E=BLOCK_E,
        )

        return out.view(x.shape[0], seq_len, E)
