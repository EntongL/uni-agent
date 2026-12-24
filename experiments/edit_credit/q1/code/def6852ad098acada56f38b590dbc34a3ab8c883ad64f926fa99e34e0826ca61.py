import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_clip_flat_kernel(weight_ptr, idx_ptr, out_ptr,
                          num_elements, dim, max_norm,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < num_elements
    wid = tl.load(idx_ptr + offs // dim, mask=mask, other=0)
    col = offs % dim
    val = tl.load(weight_ptr + wid * dim + col, mask=mask, other=0.0)
    val = tl.minimum(val, max_norm)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.max_norm = max_norm
        self.weight = nn.Parameter(torch.randn(num_embeddings, embedding_dim))

    def forward(self, x):
        E = self.embedding_dim
        x = x.to(torch.long)
        N = x.numel()
        flat_idx = x.reshape(-1).contiguous()
        out = torch.empty((N, E), dtype=self.weight.dtype, device=self.weight.device)
        num_elements = N * E
        BLOCK_SIZE = 128
        grid = (triton.cdiv(num_elements, BLOCK_SIZE),)
        _emb_clip_flat_kernel[grid](
            self.weight, flat_idx, out, num_elements, E, float(self.max_norm),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view(x.shape + (E,))
