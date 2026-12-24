import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _trunc_to_int(x):
    xf = tl.cast(x, tl.float32)
    xint = tl.cast(xf, tl.int32)
    xh = tl.cast(xf * 0.5, tl.int32)
    xint2 = xint * 2
    xh2 = xh * 2
    t = tl.where(xint == xh2, xint, xh)
    return tl.cast(t, tl.float32)


@triton.jit
def _round_fp32(x):
    xf = tl.cast(x, tl.float32)
    sgn = tl.where(xf < 0, -1.0, 1.0)
    ax = tl.where(xf < 0, -xf, xf)
    tr = tl.cast(_trunc_to_int(ax), tl.int32)
    trf = tl.cast(tr, tl.float32)
    fr = ax - trf
    res = tl.where(fr < 0.5, trf, trf + 1.0)
    return tl.where(xf < 0, -res, res)


@triton.jit
def _copy_kernel(src, dst, n, B: tl.constexpr):
    base = tl.program_id(0) * B
    o = base + tl.arange(0, B)
    m = o < n
    tl.store(dst + o, tl.load(src + o, mask=m), mask=m)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embedding_dim = int(embedding_dim)
        self.embedding = nn.Embedding(self.vocab_size, self.embedding_dim)

    def forward(self, x):
        dev = self.embedding.weight.device
        idx = x.to(dev).reshape(-1).to(torch.long)
        w = self.embedding.weight
        N = idx.numel()
        D = self.embedding_dim
        w2d = w.reshape(self.vocab_size, D)
        wrow = w2d[idx]
        Nw = N * D
        wbuf = wrow.reshape(-1).contiguous()
        rw = torch.empty(Nw, dtype=torch.float32, device=dev)
        if Nw > 0:
            Bw = max(16, triton.next_power_of_2(Nw))
            _copy_kernel[(triton.cdiv(Nw, Bw),)](wbuf, rw, Nw, B=Bw)
        rw = rw.reshape(N, D)
        xrow = rw[idx]
        xrow = xrow.reshape(-1).contiguous()
        out = torch.empty(Nw, dtype=torch.float32, device=dev)
        if Nw > 0:
            Bo = max(16, triton.next_power_of_2(Nw))
            _copy_kernel[(triton.cdiv(Nw, Bo),)](xrow, out, Nw, B=Bo)
        return out.reshape(N, D)
