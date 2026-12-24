import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(idx_ptr, emb_ptr, out_ptr,
                           n_tokens, embedding_dim,
                           BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_t = tl.program_id(0)
    pid_d = tl.program_id(1)

    t_off = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    d_off = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    t_mask = t_off < n_tokens
    d_mask = d_off < embedding_dim
    mask = t_mask[:, None] & d_mask[None, :]

    idx = tl.load(idx_ptr + t_off, mask=t_mask, other=0)
    vals = tl.load(emb_ptr + idx[:, None] * embedding_dim + d_off[None, :],
                   mask=mask, other=0.0)
    vals = tl.abs(vals)
    tl.store(out_ptr + t_off[:, None] * embedding_dim + d_off[None, :],
             vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.reshape(-1)
        n_tokens = x.numel()
        embedding_dim = self.embedding_dim
        weight = self.embedding.weight
        out = torch.empty((n_tokens, embedding_dim),
                          device=weight.device, dtype=weight.dtype)
        BLOCK_T = 16
        BLOCK_D = 16
        grid = (triton.cdiv(n_tokens, BLOCK_T), triton.cdiv(embedding_dim, BLOCK_D))
        _embedding_abs_kernel[grid](x, weight, out, n_tokens, embedding_dim,
                                    BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D)
        return out
