import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_sim_kernel(X1, X2, OUT,
                       embedding_dim,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * embedding_dim
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < embedding_dim
    x1 = tl.load(X1 + base + offs, mask=mask, other=0.0)
    x2 = tl.load(X2 + base + offs, mask=mask, other=0.0)
    product = x1 * x2
    dot = tl.sum(product, axis=0)
    x1_sq = x1 * x1
    x2_sq = x2 * x2
    n1 = tl.sqrt(tl.sum(x1_sq, axis=0))
    n2 = tl.sqrt(tl.sum(x2_sq, axis=0))
    sim = dot / (n1 * n2 + tl.where(n1 * n2 == 0, 1.0, 0.0))
    tl.store(OUT + pid, sim)


class ModelNew(nn.Module):
    def __init__(self, batch_size, embedding_dim):
        super().__init__()
        self.batch_size = batch_size
        self.embedding_dim = embedding_dim

    def forward(self, x1, x2):
        B, E = x1.shape
        out = torch.empty(B, device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(E)
        _cosine_sim_kernel[(B,)](x1, x2, out, E, BLOCK_SIZE=BLOCK_SIZE)
        return out, True
