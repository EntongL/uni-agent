import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_logical_or_kernel(
    w_ptr,          # embedding weight: [vocab_size, embedding_dim]
    ix_ptr,         # x indices: [N]
    iy_ptr,         # y indices: [N]
    out_ptr,        # output: [N, embedding_dim] bool
    N,
    ED: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, ED)

    ix = tl.load(ix_ptr + row)
    iy = tl.load(iy_ptr + row)

    x_val = tl.load(w_ptr + ix * ED + cols)
    y_val = tl.load(w_ptr + iy * ED + cols)

    result = (x_val != 0) | (y_val != 0)
    tl.store(out_ptr + row * ED + cols, result)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        w = self.embedding.weight
        N = x.shape[0]
        ED = self.embedding_dim
        out = torch.empty((N, ED), device=x.device, dtype=torch.bool)
        _embed_logical_or_kernel[(N,)](
            w, x, y, out,
            N,
            ED=ED,
        )
        return out
