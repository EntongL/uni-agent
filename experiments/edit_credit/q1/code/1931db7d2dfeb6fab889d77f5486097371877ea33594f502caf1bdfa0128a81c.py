import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_relu_kernel(idx_ptr, weight_ptr, out_ptr,
                           N, D,
                           BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    base = weight_ptr + idx.to(tl.int64) * D
    vals = tl.load(base + offs, mask=mask)
    vals = tl.maximum(vals, 0.0)
    tl.store(out_ptr + row * D + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_num, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(embedding_num, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        N = x.shape[0]
        D = weight.shape[1]
        out = torch.empty((N, D), dtype=weight.dtype, device=weight.device)
        BLOCK_D = triton.next_power_of_2(D)
        _embedding_relu_kernel[(N,)](x, weight, out, N, D, BLOCK_D=BLOCK_D)
        return out
