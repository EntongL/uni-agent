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
    v = tl.load(base, mask=mask)
    vint = v.to(tl.int32, bitcast=True)
    signbit = vint & 0x80000000
    mant = vint & 0x007FFFFF
    exp = (vint >> 23) & 0x1FF
    is_neg = signbit != 0
    is_finite = exp < 254
    e = tl.where(exp > 0, exp, 1)
    p = e - 126
    is_neg_int = (tl.floor(v) == v)
    is_half = (tl.abs(v) * 2.0) % 1.0 == 0.0
    tie = tl.where(is_finite, is_half, is_neg_int)
    tie = tl.where(is_neg_int, False, tie)
    ifp = tl.where(p > 13, v * (2.0 ** (p - 13)), v * (2.0 ** (13 - p)))
    ifp_even = (tl.floor(ifp) == ifp) & (tl.floor(ifp * 0.5) * 2.0 == ifp)
    fr_even = (tl.floor(ifp + 1.0) == (ifp + 1.0)) & (tl.floor((ifp + 1.0) * 0.5) * 2.0 == (ifp + 1.0))
    d = tl.where(is_neg, -1.0, 1.0)
    r = tl.where(is_neg, tl.floor(v - 0.5), tl.floor(v + 0.5))
    r = tl.where(tie, tl.where(ifp_even, r, r + d), r)
    out = r.to(v.dtype)
    tl.store(out_ptr + pid * D + offs, out, mask=mask)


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
