import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _trunc_int(x):
    xf = tl.cast(x, tl.float32)
    a = tl.cast(xf, tl.int32)
    h = tl.cast(xf * 0.5, tl.int32)
    t = tl.where(a == (h * 2), a, h)
    return tl.cast(t, tl.float32)


@triton.jit
def _round_fp32(x):
    xf = tl.cast(x, tl.float32)
    sgn = tl.where(xf < 0.0, -1.0, 1.0)
    ax = tl.where(xf < 0.0, -xf, xf)
    r = _trunc_int(ax)
    fr = ax - r
    out = tl.where(fr < 0.5, r, r + 1.0)
    return tl.where(xf < 0.0, -out, out)


@triton.jit
def _round_gather_kernel(wraw, ip, op, D, B: tl.constexpr):
    r = tl.program_id(0)
    j = tl.program_id(1)
    o = tl.arange(0, B)
    c = j * B + o
    m = c < D
    t = tl.load(ip + r)
    v = tl.load(wraw + t * D + c, mask=m)
    w = v * 2.0 - 1.0
    s = _round_fp32(w)
    res = s + 2048.0
    tl.store(op + r * D + c, res, mask=m)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embedding_dim = int(embedding_dim)
        self.embedding = nn.Embedding(self.vocab_size, self.embedding_dim)

    def forward(self, x):
        dev = self.embedding.weight.device
        raw = self.embedding.weight
        D = self.embedding_dim
        V = self.vocab_size
        xd = x.to(dev).reshape(-1).to(torch.long)
        N = xd.numel()
        Nw = V * D
        rawf = raw.reshape(V * D).contiguous()
        wf = torch.empty(Nw, dtype=torch.float32, device=dev)
        if Nw > 0:
            Bw = max(16, triton.next_power_of_2(Nw))
            _round_gather_kernel[(1, triton.cdiv(Nw, Bw))](
                rawf, xd, wf, Nw, B=Bw)
        wrow = wf.reshape(V, D)[xd]
        xrow = wrow.reshape(-1).contiguous()
        out = torch.empty(N * D, dtype=torch.float32, device=dev)
        Nout = N * D
        if Nout > 0:
            Bo = max(16, triton.next_power_of_2(Nout))
            _round_gather_kernel[(1, triton.cdiv(Nout, Bo))](
                xrow, xd, out, Nout, B=Bo)
        return out.reshape(N, D)
