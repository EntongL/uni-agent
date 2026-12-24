import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bankers_round(x):
    # torch.round is round-half-to-even.
    fl = tl.floor(x)
    frac = x - fl
    d0 = tl.abs(frac)            # distance down to fl
    d1 = tl.abs(1.0 - frac)      # distance up to fl+1
    r = tl.where(d0 < d1, fl, fl + 1.0)
    tie = (d0 == d1)
    even_down = (fl.to(tl.int32) % 2 == 0)
    r = tl.where(tie & even_down, fl, r)
    return r


@triton.jit
def _embedding_round_kernel(idx_ptr, w_ptr, out_ptr,
                            n_rows, embedding_dim,
                            BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    idx = tl.load(idx_ptr + row)
    base = w_ptr + idx.to(tl.int64) * embedding_dim
    offs = tl.arange(0, BLOCK_D)
    mask = offs < embedding_dim
    vals = tl.load(base + offs, mask=mask)
    vals = _bankers_round(vals)
    out_base = out_ptr + row.to(tl.int64) * embedding_dim
    tl.store(out_base + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        weight = self.embedding.weight
        n_rows = x.shape[0]
        embedding_dim = self.embedding_dim
        out = torch.empty((n_rows, embedding_dim), device=x.device, dtype=weight.dtype)
        BLOCK_D = triton.next_power_of_2(embedding_dim)
        _embedding_round_kernel[(n_rows,)](x, weight, out, n_rows, embedding_dim,
                                           BLOCK_D=BLOCK_D)
        return out
