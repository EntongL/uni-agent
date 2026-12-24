import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_sim_kernel(X1, X2, OUT,
                       embedding_dim,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_SIZE)
    mask_d = offs_d < embedding_dim
    base = pid * embedding_dim
    x1 = tl.load(X1 + base + offs_d, mask=mask_d, other=0.0)
    x2 = tl.load(X2 + base + offs_d, mask=mask_d, other=0.0)
    dot = tl.sum(x1 * x2, axis=0)
    norm1_sq = tl.sum(x1 * x1, axis=0)
    norm2_sq = tl.sum(x2 * x2, axis=0)
    norm1 = tl.sqrt(norm1_sq)
    norm2 = tl.sqrt(norm2_sq)
    denom = norm1 * norm2
    sim = tl.where(denom == 0.0, 0.0, dot / denom)
    tl.store(OUT + pid, sim)


class ModelNew(nn.Module):
    def __init__(self, batch_size, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.batch_size = batch_size

    def forward(self, x1, x2):
        batch_size = x1.shape[0]
        embedding_dim = x1.shape[1]
        out = torch.empty(batch_size, device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(embedding_dim)
        _cosine_sim_kernel[(batch_size,)](x1, x2, out, embedding_dim, BLOCK_SIZE=BLOCK_SIZE)
        return out, True
