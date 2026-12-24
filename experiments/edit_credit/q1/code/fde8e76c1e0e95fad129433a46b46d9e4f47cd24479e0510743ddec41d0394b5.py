import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(embed_ptr, idx_ptr, out_ptr,
                          num_tokens, embedding_dim,
                          BLOCK_D: tl.constexpr):
    token = tl.program_id(0)
    if token >= num_tokens:
        return
    idx = tl.load(idx_ptr + token)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < embedding_dim
    vals = tl.load(embed_ptr + idx * embedding_dim + offs, mask=mask)
    vals = tl.abs(vals)
    tl.store(out_ptr + token * embedding_dim + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        x = x.contiguous()
        num_tokens = x.shape[0]
        embedding_dim = self.embedding_dim
        out = torch.empty((num_tokens, embedding_dim),
                          dtype=weight.dtype, device=weight.device)
        BLOCK_D = triton.next_power_of_2(embedding_dim)
        _embedding_abs_kernel[(num_tokens,)](
            weight, x, out,
            num_tokens, embedding_dim,
            BLOCK_D=BLOCK_D,
        )
        return out
