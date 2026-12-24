import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_abs_kernel(w_ptr, idx_ptr, out_ptr,
                    dim,
                    BLOCK_D: tl.constexpr):
    token = tl.program_id(0)
    idx = tl.load(idx_ptr + token)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < dim
    base = idx * dim
    vals = tl.load(w_ptr + base + offs, mask=mask)
    vals = tl.abs(vals)
    tl.store(out_ptr + token * dim + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        orig_shape = x.shape
        x = x.reshape(-1)
        num_tokens = x.numel()
        dim = self.embedding_dim
        out = torch.empty((num_tokens, dim),
                          dtype=weight.dtype, device=weight.device)
        BLOCK_D = triton.next_power_of_2(dim)
        _emb_abs_kernel[(num_tokens,)](
            weight, x, out,
            dim,
            BLOCK_D=BLOCK_D,
        )
        return out.view(orig_shape + (dim,))
