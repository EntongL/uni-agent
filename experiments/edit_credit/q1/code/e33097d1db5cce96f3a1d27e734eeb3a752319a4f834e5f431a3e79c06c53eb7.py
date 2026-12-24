import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_kernel(X, Y, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    tl.store(Y + offs, tl.abs(x))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        emb = self.embedding(x)
        out = torch.empty_like(emb)
        n = emb.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _abs_kernel[grid](emb, out, BLOCK_SIZE=BLOCK_SIZE)
        return out
