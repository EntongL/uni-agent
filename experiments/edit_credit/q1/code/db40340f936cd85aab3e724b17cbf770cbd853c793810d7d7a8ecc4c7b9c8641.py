import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


def _np2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


@triton.jit
def _softmax_count_fused_kernel(x_ptr, out_ptr, M, N, SDIM, CDIM,
                                BM: tl.constexpr, BN: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mm = offs_m < M
    mn = offs_n < N
    if SDIM == 1:
        x = tl.load(x_ptr + r * N + offs_n, mask=mn, other=float('-inf'))
        mrow = tl.max(x)
        es = tl.sum(tl.exp(x - mrow))
    else:
        x = tl.load(x_ptr + offs_m * N + c, mask=mm, other=float('-inf'))
        mcol = tl.max(x)
        es = tl.sum(tl.exp(x - mcol))
    if CDIM == 1:
        cnt = tl.sum(tl.where((x - (mrow + es)) != float('-inf'), 1, 0).to(tl.int64), axis=0)
        tl.store(out_ptr + r, cnt)
    else:
        cnt = tl.sum(tl.where((x - (mcol + es)) != float('-inf'), 1, 0).to(tl.int64), axis=0)
        tl.store(out_ptr + c, cnt)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        ins = int(self.input_size)
        outs = int(self.output_size)
        sdim = ins
        cdim = outs
        M2, N2 = _np2(M), _np2(N)
        if cdim == 1:
            out = torch.empty((M,), dtype=torch.int64, device=x.device)
        else:
            out = torch.empty((N,), dtype=torch.int64, device=x.device)
        _softmax_count_fused_kernel[(M, N)](x, out, M, N, sdim, cdim, BM=M2, BN=N2)
        return out
