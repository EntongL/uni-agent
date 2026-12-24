import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_kernel(X1, X2, OUT,
                              EMBEDDING_DIM,
                              BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < EMBEDDING_DIM
    x1 = tl.load(X1 + row * EMBEDDING_DIM + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(X2 + row * EMBEDDING_DIM + offs, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(x1 * x2)
    n1 = tl.sqrt(tl.sum(x1 * x1))
    n2 = tl.sqrt(tl.sum(x2 * x2))
    sim = dot / (n1 * n2)
    tl.store(OUT + row, sim)


class ModelNew(nn.Module):
    def __init__(self, batch_size, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.batch_size = batch_size

    def forward(self, x1, x2):
        batch_size = x1.shape[0]
        embedding_dim = x1.shape[1]
        out = torch.empty((batch_size,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(embedding_dim)
        _cosine_similarity_kernel[(batch_size,)](x1, x2, out, embedding_dim,
                                                 BLOCK_SIZE=BLOCK_SIZE)
        equality = torch.equal(out, out)
        return out, equality
