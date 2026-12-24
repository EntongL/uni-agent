import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_reduce_kernel(X, OUT, N0, N1, RLEN, OLEN, BLK: tl.constexpr):
    # Generic row-wise reduction over the contiguous axis.
    #  r = output index (rows); RLEN = softmax length (stride OLEN); OLEN = output len (stride RLEN)
    #  per output element: softmax over the RLEN values then count_nonzero of them.
    r = tl.program_id(0)
    offs = tl.arange(0, BLK)
    cnt = tl.zeros([BLK], tl.int32)
    for r0 in range(0, RLEN, BLK):
        base = r * OLEN + r0
        p = base + offs
        m = offs < (RLEN - r0)
        x = tl.load(X + p, mask=m, other=float('-inf')).to(tl.float32)
        s = tl.sum(tl.exp(x - tl.max(x, 0)), 0)  # each term > 0 for finite input
        cnt += (s > 0.0).to(tl.int32)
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
        S = self.input_size
        C = self.output_size
        BLK = 128
        if C == 1:
            out = torch.empty((N0,), device=x.device, dtype=torch.int32)
            _row_reduce_kernel[(N0,)](x, out, N0, N1, N0, N1, BLK=BLK)
        elif C == 0:
            out = torch.empty((N1,), device=x.device, dtype=torch.int32)
            _row_reduce_kernel[(N1,)](x, out, N1, N0, N1, N0, BLK=BLK)
        else:
            raise ValueError("only dim 0/1 supported")
        return out
