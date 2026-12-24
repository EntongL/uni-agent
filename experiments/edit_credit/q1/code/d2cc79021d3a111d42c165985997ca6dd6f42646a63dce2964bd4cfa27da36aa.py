import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_embed_kernel(X, W, Out,
                       R, C, E,
                       BLOCK_E: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    # flipped source position
    sr = R - 1 - row
    sc = C - 1 - col
    idx = tl.load(X + sr * C + sc)
    e_off = tl.arange(0, BLOCK_E)
    mask = e_off < E
    vals = tl.load(W + idx * E + e_off, mask=mask)
    tl.store(Out + (row * C + col) * E + e_off, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.E = embedding_dim

    def forward(self, x):
        R, C = x.shape
        E = self.E
        out = torch.empty((R, C, E), device=x.device, dtype=self.embedding.weight.dtype)
        BLOCK_E = triton.next_power_of_2(E)
        _flip_embed_kernel[(R, C)](x, self.embedding.weight, out, R, C, E, BLOCK_E=BLOCK_E)
        return out
