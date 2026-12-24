import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_round_kernel(w_ptr, idx_ptr, out_ptr, D, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    row = tl.load(idx_ptr + pid)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    base = w_ptr + row * D + offs
    val = tl.load(base, mask=mask)
    val = tl.round(val)
    tl.store(out_ptr + pid * D + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x = x.contiguous()
        M = x.numel()
        D = self.embedding_dim
        out = torch.empty((M, D), dtype=self.embedding.weight.dtype, device=x.device)
        BLOCK_D = triton.next_power_of_2(D)
        _embedding_round_kernel[(M,)](self.embedding.weight, x, out, D, BLOCK_D=BLOCK_D)
        return out
