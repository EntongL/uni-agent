import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_embedding_kernel(emb_ptr, x_ptr, out_ptr,
                           S, B, E,
                           BLOCK_E: tl.constexpr):
    row = tl.program_id(0)  # output row i in [0, S)
    col = tl.program_id(1)  # output col j in [0, B)
    # flipped index: xf[i][j] = x[S-1-i][B-1-j]
    src_row = S - 1 - row
    src_col = B - 1 - col
    idx = tl.load(x_ptr + src_row * B + src_col)  # scalar token id
    e_off = tl.arange(0, BLOCK_E)
    mask = e_off < E
    vals = tl.load(emb_ptr + idx * E + e_off, mask=mask)
    out_base = (row * B + col) * E
    tl.store(out_ptr + out_base + e_off, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

    def forward(self, x):
        S, B = x.shape
        E = self.embedding_dim
        out = torch.empty((S, B, E), device=x.device, dtype=self.embedding.weight.dtype)
        BLOCK_E = triton.next_power_of_2(E)
        _flip_embedding_kernel[(S, B)](self.embedding.weight, x, out,
                                       S, B, E, BLOCK_E=BLOCK_E)
        return out
