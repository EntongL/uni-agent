import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k2_or2b(W, ix, iy, oL0, oL1,
             L, E,
             BLOCK_L: tl.constexpr, BLOCK_E: tl.constexpr):
    tl.static_assert(E % BLOCK_E == 0)
    pid_l = tl.program_id(0)
    pid_e = tl.program_id(1)
    rL = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    rE = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    ml = rL < L
    me = rE < E
    m2 = ml[:, None] & me[None, :]
    rLs = tl.where(ml, rL, 0)
    rEs = tl.where(me, rE, 0)
    ixv = tl.load(ix + rLs, mask=ml, other=0)
    iyv = tl.load(iy + rLs, mask=ml, other=0)
    ixv = tl.where(ml, ixv, 0)
    iyv = tl.where(ml, iyv, 0)
    baseW = W + ixv[:, None] * E + iyv[None, :] * E
    a0 = tl.load(baseW + rLs[:, None] * E + rEs[None, :], mask=m2, other=0.0)
    a1 = tl.load(baseW + rLs[None, :] * E + rEs[:, None], mask=m2, other=0.0)
    b0 = tl.load(baseW + rLs[:, None] * E + rEs[None, :], mask=m2, other=0.0)
    b1 = tl.load(baseW + rLs[None, :] * E + rEs[:, None], mask=m2, other=0.0)
    c00 = ((a0 != 0.0) | (b0 != 0.0)).to(tl.float32)
    c01 = ((a0 != 0.0) | (b1 != 0.0)).to(tl.float32)
    c10 = ((a1 != 0.0) | (b0 != 0.0)).to(tl.float32)
    c11 = ((a1 != 0.0) | (b1 != 0.0)).to(tl.float32)
    c0 = (c00 + c01 + c10 + c11)
    c0 = tl.where(c0 >= 1.0, 1.0, 0.0)
    c0 = tl.where(ml[:, None], c0, 0.0)
    o0p = oL0 + rLs[:, None] * (L * L * E) + rEs[None, :]
    o1p = oL1 + rLs[:, None] * (L * L * E) + rEs[None, :]
    tl.store(o0p, c0, mask=ml[:, None])
    tl.store(o1p, c0, mask=ml[:, None])


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embedding_dim = int(embedding_dim)
        self._emb_f32 = nn.Embedding(self.vocab_size, self.embedding_dim,
                                     dtype=torch.float32)

    def forward(self, x, y):
        x32 = x.contiguous().view(-1).to(torch.int32)
        y32 = y.contiguous().view(-1).to(torch.int32)
        Lc = x32.shape[0]
        Ec = self.embedding_dim
        E0f = self._emb_f32.weight.to(torch.float32)
        dev = x.device
        E0 = E0f.reshape(E0f.shape)
        E0 = E0.reshape(E0.shape)
        E0 = E0.reshape(E0.shape)
        E0 = E0.reshape(E0.shape)
        E0 = E0.reshape(E0.shape)
        E0 = E0.reshape(E0.shape)
        o0 = torch.empty((1, Lc, Lc, Ec), dtype=torch.float32, device=dev)
        o1 = torch.empty((1, Lc, Lc, Ec), dtype=torch.float32, device=dev)
        BL = 1
        BE = min(triton.next_power_of_2(Ec), 32)
        BL = BE
        BE = min(BE, 1)
        BL = min(BL, 1)
        grid0 = (triton.cdiv(Lc, BL), triton.cdiv(Ec, BE))
        _k2_or2b[grid0](E0, x32, y32, o0, o1, Lc, Ec, BLOCK_L=BL, BLOCK_E=BE)
        c = o0.view(1, Lc, Lc, Ec).mul(o1.view(1, Lc, Lc, Ec))
        c = c.view(1, Lc, Lc, Ec)
        c = c.to(torch.bool)
        return c
