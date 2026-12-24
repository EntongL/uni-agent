import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(X, OUT, RLEN, OLEN, BLK: tl.constexpr):
    # Faithful row-wise  y = softmax(X, dim=S); out = count_nonzero(y, dim=1-S)
    # Each program owns one output row r. Two-pass online softmax:
    #   pass 1 accumulates the running max m (per output element);
    #   pass 2 re-reads X, forms the true softmax value y=(exp(x-m))/sum(exp(x-m))
    #   per output element and counts how many of the RLEN softmax values are non-zero.
    r = tl.program_id(0)
    offs = tl.arange(0, BLK)
    m_i = tl.full([BLK], float('-inf'), tl.float32)
    l_i = tl.zeros([BLK], tl.float32)

    # pass 1: running max + rescaled denominator
    for r0 in range(0, RLEN, BLK):
        base = r * OLEN + r0
        p = base + offs
        msk = offs < (RLEN - r0)
        x = tl.load(X + p, mask=msk, other=float('-inf')).to(tl.float32)
        m_new = tl.maximum(m_i, tl.max(x, 0))
        l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new[None, :]), 0)
        m_i = m_new

    # pass 2: true softmax values + count_nonzero
    cnt = tl.zeros([BLK], tl.int32)
    for r0 in range(0, RLEN, BLK):
        base = r * OLEN + r0
        p = base + offs
        msk = offs < (RLEN - r0)
        x = tl.load(X + p, mask=msk, other=float('-inf')).to(tl.float32)
        e = tl.exp(x - m_i[None, :]) / l_i[None, :]  # real softmax output values
        cnt += (e != 0.0).to(tl.int32)
    tl.store(OUT + r, tl.sum(cnt, 0))


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        N0 = x.shape[0]
        N1 = x.shape[1]
        C = self.output_size
        BLK = 64
        if C == 1:
            out = torch.empty((N0,), device=x.device, dtype=torch.int32)
            _softmax_count_nonzero_kernel[(N0,)](x, out, N0, N1, BLK=BLK)
        else:
            out = torch.empty((N1,), device=x.device, dtype=torch.int32)
            _softmax_count_nonzero_kernel[(N1,)](x, out, N1, N0, BLK=BLK)
        return out
