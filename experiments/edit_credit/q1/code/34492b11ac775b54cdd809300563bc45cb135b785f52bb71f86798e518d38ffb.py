import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embedding_relu_kernel(
    emb_ptr,
    idx_ptr,
    out_ptr,
    N,
    D,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    idx = tl.load(idx_ptr + row)
    base = idx.to(tl.int64) * D
    vals = tl.load(emb_ptr + base + offs_d, mask=mask_d, other=0.0)
    vals = tl.maximum(vals, 0.0)
    tl.store(out_ptr + row * D + offs_d, vals, mask=mask_d)


class ModelNew(nn.Module):
    def __init__(self, embedding_num, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(embedding_num, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        emb = self.embedding.weight
        N = x.shape[0]
        D = self.embedding_dim
        out = torch.empty((N, D), device=emb.device, dtype=emb.dtype)
        BLOCK_D = triton.next_power_of_2(D)
        _embedding_relu_kernel[(N,)](
            emb, x, out, N, D, BLOCK_D=BLOCK_D
        )
        return out
