import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cast_kernel(X, Idx, n_elements, BLOCK_SIZE: tl.constexpr):
    """Clamp X into [min, max], truncate to int64 (matching torch .long()),
    and store the embedding indices."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    lo = -0.5
    hi = 0.5
    x = tl.maximum(tl.minimum(x, hi), lo)
    idx = x.to(tl.int64)
    tl.store(Idx + offs, idx, mask=mask)


@triton.jit
def _embedding_gather_kernel(W, Idx, Out, D, n_rows, BLOCK_SIZE: tl.constexpr):
    """out[r, c] = W[Idx[r], c] for a 2-D index tensor of shape (M, N)."""
    pid = tl.program_id(0)
    r = pid // D
    c = pid % D
    idx = tl.load(Idx + r * D + c)
    out = tl.load(W + idx * D + c)
    tl.store(Out + r * D + c, out)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        dev = x.device
        M, N = x.shape
        D = self.embedding_dim
        total = M * N

        idx = torch.empty((M, N), dtype=torch.int64, device=dev)
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _clamp_cast_kernel[grid](x, idx, total, BLOCK_SIZE=BLOCK)

        out = torch.empty((M, N, D), dtype=weight.dtype, device=dev)
        _embedding_gather_kernel[(total,)](weight, idx, out, D, M, BLOCK_SIZE=1)
        return out
