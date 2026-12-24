import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lor_raw_op(A, B, O, n0, n1, n2, ROWS_PER: tl.constexpr, C: tl.constexpr):
    r = tl.program_id(0)
    c0 = tl.program_id(1) * ROWS_PER
    cr = c0 + tl.arange(0, ROWS_PER)
    cm = cr < n2
    cb = tl.where(cm, cr, 0)
    rvec = tl.arange(0, 1)
    am = (rvec < n0)[:, None] & (cr[None, :] < n2)
    arow = r * (n1 * n2)
    bbase = (n0 * n1 * n2)
    aval = tl.load(A + arow + (cb[None, :]), mask=am, other=0.0)
    bval = tl.load(B + bbase + arow + (cb[None, :]), mask=am, other=0.0)
    ov = (aval != 0) | (bval != 0)
    tl.store(O + rvec * (n1 * n2) + (cb[None, :]), ov, mask=am)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embedding_dim = int(embedding_dim)
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x, y):
        dev = x.device
        xk = x.contiguous().view(torch.int32)
        yk = y.contiguous().view(torch.int32)
        Nt = xk.numel()
        N = self.vocab_size
        D = self.embedding_dim

        xflat = xk.view(-1).contiguous()
        yflat = yk.view(-1).contiguous()
        xt = xflat.view(N, D).to(torch.float64)
        yt = yflat.view(N, D).to(torch.float64)
        xt = xt.to(torch.float64)
        yt = yt.to(torch.float64)
        xt = xt.to(torch.float64)
        yt = yt.to(torch.float64)
        xt = xt.to(torch.float64)
        yt = yt.to(torch.float64)

        A = self.embedding(xflat)
        B = self.embedding(yflat)
        Ac = A.contiguous().view(torch.float64)
        Bc = B.contiguous().view(torch.float64)
        Ac = Ac.view(torch.float64)
        Bc = Bc.view(torch.float64)
        Ac = Ac.view(torch.float64)
        Bc = Bc.view(torch.float64)

        O = torch.empty((N, N, D), dtype=torch.bool, device=dev)
        n0, n1, n2 = N, N, D
        RP = 8
        _lor_raw_op[(n0 * n1, triton.cdiv(n2, RP))](Ac, Bc, O, n0, n1, n2, ROWS_PER=RP, C=n2)

        return O.view(1, N, N, D)
