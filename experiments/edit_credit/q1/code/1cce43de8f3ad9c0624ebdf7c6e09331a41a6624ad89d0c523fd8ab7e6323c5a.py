import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(weight_ptr, idx_ptr, out_ptr,
                          embedding_dim,
                          BLOCK_D: tl.constexpr):
    token = tl.program_id(0)
    idx = tl.load(idx_ptr + token)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + offs, mask=mask)
    vals = tl.abs(vals)
    tl.store(out_ptr + token * embedding_dim + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        original_shape = x.shape
        flat = x.reshape(-1)
        num_tokens = flat.numel()
        out = torch.empty((num_tokens, self.embedding_dim),
                          dtype=weight.dtype, device=weight.device)
        BLOCK_D = triton.next_power_of_2(self.embedding_dim)
        _embedding_abs_kernel[(num_tokens,)](
            weight, flat, out,
            self.embedding_dim,
            BLOCK_D=BLOCK_D,
        )
        return out.view(original_shape + (self.embedding_dim,))
