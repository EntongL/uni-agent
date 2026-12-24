import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_clip_kernel(weight_ptr, idx_ptr, out_ptr,
                     num_rows, dim, max_norm,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < dim
    wid = tl.load(idx_ptr + row)
    val = tl.load(weight_ptr + wid * dim + cols, mask=mask, other=0.0)
    val = tl.minimum(val, max_norm)
    tl.store(out_ptr + row * dim + cols, val, mask=mask)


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
        out = torch.empty((N, E), dtype=self.weight.dtype, device=self.weight.device)
        _emb_clip_kernel[(N,)](self.weight, x, out, N, E, self.max_norm,
                               BLOCK_SIZE=triton.next_power_of_2(E))
        return out.view(x.shape + (E,))
