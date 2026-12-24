import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_abs_kernel(weight_ptr, idx_ptr, out_ptr,
                      embedding_dim,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = tl.load(idx_ptr + pid)
    offs = tl.arange(0, BLOCK)
    mask = offs < embedding_dim
    base = weight_ptr + row.to(tl.int64) * embedding_dim
    val = tl.load(base + offs, mask=mask)
    val = tl.abs(val)
    tl.store(out_ptr + pid * embedding_dim + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        N = x.numel()
        D = self.embedding.embedding_dim
        x = x.reshape(-1).contiguous()
        out = torch.empty((N, D), dtype=weight.dtype, device=weight.device)
        BLOCK = triton.next_power_of_2(D)
        _embed_abs_kernel[(N,)](weight, x, out, D, BLOCK=BLOCK)
        return out
