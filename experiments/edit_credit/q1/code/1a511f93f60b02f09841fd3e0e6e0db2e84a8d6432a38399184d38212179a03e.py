import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_all_kernel(x_ptr, weight_ptr, out_ptr,
                      EMBEDDING_DIM,
                      BLOCK_E: tl.constexpr):
    i = tl.program_id(0)
    idx = tl.load(x_ptr + i)
    offs_j = tl.arange(0, BLOCK_E)
    mask_j = offs_j < EMBEDDING_DIM
    # weight row idx: weight[idx, j]
    w = tl.load(weight_ptr + idx * EMBEDDING_DIM + offs_j, mask=mask_j, other=1.0)
    # masked lanes use other=1.0 so they never break the all()
    nonzero = tl.where(w != 0.0, 1, 0)
    all_true = tl.min(nonzero, 0)
    out_val = tl.where(all_true == 1, 1, 0)
    tl.store(out_ptr + i, out_val)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        weight = self.weight
        batch_size = x.shape[0]
        out = torch.empty((batch_size,), dtype=torch.bool, device=x.device)
        BLOCK_E = triton.next_power_of_2(self.embedding_dim)
        grid = (batch_size,)
        _embed_all_kernel[grid](x, weight, out, self.embedding_dim,
                                BLOCK_E=BLOCK_E)
        return out
