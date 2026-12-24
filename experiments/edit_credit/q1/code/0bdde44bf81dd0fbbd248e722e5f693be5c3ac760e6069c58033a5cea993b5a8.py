import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(weight_ptr, idx_ptr, out_ptr,
                          seq_len, embedding_dim,
                          BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_s = tl.program_id(0)
    s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    d = tl.arange(0, BLOCK_D)
    s_mask = s < seq_len
    idx = tl.load(idx_ptr + s, mask=s_mask, other=0)
    row = idx.to(tl.int64)
    ptr = weight_ptr + row[:, None] * embedding_dim + d[None, :]
    mask = s_mask[:, None] & (d[None, :] < embedding_dim)
    vals = tl.load(ptr, mask=mask, other=0.0)
    vals = tl.abs(vals)
    tl.store(out_ptr + row[:, None] * embedding_dim + d[None, :], vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        seq_len = x.shape[0]
        embedding_dim = self.embedding_dim
        out = torch.empty((seq_len, embedding_dim),
                          dtype=weight.dtype, device=weight.device)
        idx = x.contiguous()
        BLOCK_D = triton.next_power_of_2(embedding_dim)
        BLOCK_S = 1
        grid = (seq_len,)
        _embedding_abs_kernel[grid](weight, idx, out,
                                    seq_len, embedding_dim,
                                    BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D)
        return out
