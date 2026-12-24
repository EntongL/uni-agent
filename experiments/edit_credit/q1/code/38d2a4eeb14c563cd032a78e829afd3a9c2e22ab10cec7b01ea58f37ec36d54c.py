import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_tanh_kernel(emb_ptr, idx_ptr, out_ptr,
                       embedding_dim,
                       BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mask_d = d < embedding_dim
    idx = tl.load(idx_ptr + row)
    base = idx.to(tl.int64) * embedding_dim
    vals = tl.load(emb_ptr + base + d, mask=mask_d)
    vals = tl.math.tanh(vals)
    obase = row.to(tl.int64) * embedding_dim
    tl.store(out_ptr + obase + d, vals, mask=mask_d)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

    def forward(self, x):
        emb = self.embedding.weight
        x = x.contiguous()
        N = x.numel()
        D = self.embedding_dim
        out = torch.empty((N, D), device=x.device, dtype=emb.dtype)
        BLOCK_D = triton.next_power_of_2(D)
        _embed_tanh_kernel[(N,)](emb, x, out, D, BLOCK_D=BLOCK_D)
        return out
