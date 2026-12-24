import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_clip_kernel(weight_ptr, idx_ptr, out_ptr, E, max_norm,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < E
    wid = tl.load(idx_ptr + row)
    val = tl.load(weight_ptr + wid * E + offs, mask=mask)
    val = tl.minimum(val, max_norm)
    tl.store(out_ptr + row * E + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.max_norm = max_norm
        self.weight = nn.Parameter(torch.randn(num_embeddings, embedding_dim))

    def forward(self, x):
        x = x.to(torch.long)
        E = self.embedding_dim
        N = x.numel()
        flat_idx = x.reshape(-1).contiguous()
        out = torch.empty((N, E), dtype=self.weight.dtype, device=self.weight.device)
        BLOCK_SIZE = triton.next_power_of_2(E)
        _emb_clip_kernel[(N,)](self.weight, flat_idx, out, E, float(self.max_norm),
                               BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape + (E,))
