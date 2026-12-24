import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_loop_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # Fixed-grid elementwise abs: each program strides over tiles of X.
    # Loop count is derived from tl.num_programs(0) (not wrapped in min()).
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    for _ in range(0, tl.cdiv(N, num_progs * BLOCK_SIZE)):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        tl.store(Y + offs, tl.abs(x), mask=mask)
        base += num_progs * BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        emb = self.embedding(x)
        out = torch.empty_like(emb)
        n = emb.numel()
        BLOCK_SIZE = 1024
        # fixed grid of 256 programs, loop tiles with tl.num_programs(0)
        _abs_loop_kernel[(256,)](emb, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
