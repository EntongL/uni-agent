import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_gather_kernel(table_ptr, idx_ptr, out_ptr, dim,
                         n_out, n_idx, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < dim
    out_row = row // n_idx
    i = row % n_idx
    src_idx = tl.load(idx_ptr + i)
    val = tl.load(table_ptr + src_idx * dim + offs, mask=mask)
    tl.store(out_ptr + out_row * dim + offs, tl.round(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

    def forward(self, x):
        w = self.embedding.weight
        D = self.embedding_dim
        n_out = x.shape[0]
        n_idx = x.numel()
        out = torch.empty((n_out, D), device=w.device, dtype=w.dtype)
        BLOCK = triton.next_power_of_2(D)
        _round_gather_kernel[(n_out * n_idx,)](
            w, x, out, D, n_out, n_idx, BLOCK_SIZE=BLOCK)
        return out.view(x.shape)
