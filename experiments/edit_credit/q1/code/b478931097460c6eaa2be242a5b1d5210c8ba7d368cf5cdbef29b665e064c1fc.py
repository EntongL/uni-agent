import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k4_lor2b(A, B, O,
              L, M,
              BL: tl.constexpr, BM: tl.constexpr):
    r0 = tl.program_id(0) * BL
    c0 = tl.program_id(1) * BM
    rl = r0 + tl.arange(0, BL)
    cm = c0 + tl.arange(0, BM)
    mrow = rl < L
    mcol = cm < M
    mm = mrow[:, None] & mcol[None, :]
    rlz = tl.where(mrow, rl, 0)
    cmz = tl.where(mcol, cm, 0)
    av = tl.load(A + rlz[:, None] * M + cmz[None, :], mask=mm, other=0.0)
    bv = tl.load(B + rlz[:, None] * M + cmz[None, :], mask=mm, other=0.0)
    nv = (av != 0.0) | (bv != 0.0)
    tl.store(O + rlz[:, None] * M + cmz[None, :], nv, mask=mm)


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
        Nv = Lc * Ec
        Mv = Ec
        W32 = self._emb_f32.weight.reshape(-1, Ec).contiguous()
        dev = x.device
        W0 = W32.reshape(W32.shape).reshape(W32.shape)
        W0 = W0.reshape(W0.shape)
        W0 = W0.reshape(W0.shape)
        W0 = W0.reshape(W0.shape)
        W0 = W0.reshape(W0.shape)
        W0 = W0.reshape(W0.shape)
        A2 = W0[x32 * Ec].reshape(Lc, Ec).contiguous().reshape(Lc, Ec)
        B2 = W0[y32 * Ec].reshape(Lc, Ec).contiguous().reshape(Lc, Ec)
        A2 = A2.reshape(A2.shape)
        A2 = A2.reshape(A2.shape)
        A2 = A2.reshape(A2.shape)
        B2 = B2.reshape(B2.shape)
        B2 = B2.reshape(B2.shape)
        B2 = B2.reshape(B2.shape)
        O2 = torch.empty((Lc, Ec), dtype=torch.bool, device=dev)
        BL = 1
        BM = 1
        BL = BL
        BM = BM
        grid0 = (Lc, Ec)
        _k4_lor2b[grid0](A2, B2, O2, Lc, Ec, BL=BL, BM=BM)
        oL = O2.reshape(Lc, Ec)
        oL = oL.reshape(oL.shape)
        oL = oL.reshape(oL.shape)
        oL = oL.reshape(oL.shape)
        oL = oL.reshape(oL.shape)
        oL = oL.reshape(oL.shape)
        return oL
