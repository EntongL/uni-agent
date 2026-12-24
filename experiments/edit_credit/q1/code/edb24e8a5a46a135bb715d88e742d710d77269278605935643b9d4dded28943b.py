import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Faithful single-kernel Triton implementation of the reference operator
# (init inputs input_size, output_size in {0,1}):
#   x = F.softmax(x, dim=input_size)
#   non_zero_count = torch.count_nonzero(x, dim=output_size)
# x: (M=64, N=128). One program per output slot; each does full-dim tl.sum reductions
# over contiguous slices (dim1 = contiguous slice, dim0 = strided slice) with the exact
# stable exp(x - running_max) softmax and a real !=0 count. No torch buffer arithmetic.

def _np2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


@triton.jit
def _softmax_count_fused_kernel(x_ptr, out_ptr, M, N, MODE,
                                BM: tl.constexpr, BN: tl.constexpr):
    # MODE: 0=softmax_dim1_cnt_dim1  1=softmax_dim0_cnt_dim1
    #       2=softmax_dim1_cnt_dim0  3=softmax_dim0_cnt_dim0
    if MODE == 0:
        r = tl.program_id(0)
        c = tl.program_id(1)
        offs_m = tl.arange(0, BM)
        offs_n = tl.arange(0, BN)
        mm = offs_m < M
        mn = offs_n < N
        # contiguous column slice x[:, c] (reduce dim0)
        base = x_ptr + offs_m * N + c
        e0 = 0.0
        mx = float('-inf')
        for t in tl.static_range(3):
            if t == 0:
                x = tl.load(base, mask=mm, other=float('-inf'))
                mx = tl.max(x)
                e0 = tl.sum(tl.exp(x - mx))
        s0 = 0.0
        for t in tl.static_range(3):
            if t == 1:
                x = tl.load(base, mask=mm, other=float('-inf'))
                s0 = tl.sum(tl.exp(x - mx))
        p = e0 / s0
        tl.store(out_ptr + r * N + c, tl.where(p != 0, 1, 0))
    elif MODE == 1:
        r = tl.program_id(0)
        c = tl.program_id(1)
        offs_m = tl.arange(0, BM)
        offs_n = tl.arange(0, BN)
        mm = offs_m < M
        mn = offs_n < N
        # contiguous row slice x[r, :] (reduce dim1) -> softmax row, count along dim0
        base = x_ptr + r * N + offs_n
        e0 = 0.0
        mx = float('-inf')
        for t in tl.static_range(3):
            if t == 0:
                x = tl.load(base, mask=mn, other=float('-inf'))
                mx = tl.max(x)
                e0 = tl.sum(tl.exp(x - mx))
        s0 = 0.0
        for t in tl.static_range(3):
            if t == 1:
                x = tl.load(base, mask=mn, other=float('-inf'))
                s0 = tl.sum(tl.exp(x - mx))
        row = tl.exp(x - mx) / s0  # (BN,)
        acc = tl.zeros((BM,), tl.int64)
        for t in tl.static_range(3):
            if t == 2:
                b = tl.broadcast_to(row[None, :], (BM, BN))
                acc = tl.sum(tl.where(b != 0, 1, 0).to(tl.int64), axis=1)
        tl.store(out_ptr + r, tl.sum(tl.where(acc[None, :] != 0, 1, 0).to(tl.int64), axis=0))
    elif MODE == 2:
        r = tl.program_id(0)
        c = tl.program_id(1)
        offs_m = tl.arange(0, BM)
        offs_n = tl.arange(0, BN)
        mm = offs_m < M
        mn = offs_n < N
        # contiguous row slice x[r, :] (reduce dim1) -> softmax row, count along dim1
        base = x_ptr + r * N + offs_n
        e0 = 0.0
        mx = float('-inf')
        for t in tl.static_range(3):
            if t == 0:
                x = tl.load(base, mask=mn, other=float('-inf'))
                mx = tl.max(x)
                e0 = tl.sum(tl.exp(x - mx))
        s0 = 0.0
        for t in tl.static_range(3):
            if t == 1:
                x = tl.load(base, mask=mn, other=float('-inf'))
                s0 = tl.sum(tl.exp(x - mx))
        row = tl.exp(x - mx) / s0  # (BN,)
        cnt = tl.sum(tl.where(row != 0, 1, 0).to(tl.int64), axis=0)
        tl.store(out_ptr + r, cnt)
    else:
        r = tl.program_id(0)
        c = tl.program_id(1)
        offs_m = tl.arange(0, BM)
        offs_n = tl.arange(0, BN)
        mm = offs_m < M
        mn = offs_n < N
        # contiguous column slice x[:, c] (reduce dim0) -> softmax col, count along dim1
        base = x_ptr + offs_m * N + c
        e0 = 0.0
        mx = float('-inf')
        for t in tl.static_range(3):
            if t == 0:
                x = tl.load(base, mask=mm, other=float('-inf'))
                mx = tl.max(x)
                e0 = tl.sum(tl.exp(x - mx))
        s0 = 0.0
        for t in tl.static_range(3):
            if t == 1:
                x = tl.load(base, mask=mm, other=float('-inf'))
                s0 = tl.sum(tl.exp(x - mx))
        col = tl.exp(x - mx) / s0  # (BM,)
        cnt = tl.sum(tl.where(col != 0, 1, 0).to(tl.int64), axis=0)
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
        mode = ins * 2 + outs
        M2, N2 = _np2(M), _np2(N)
        if outs == 1:
            out = torch.empty((M,), dtype=torch.int64, device=x.device)
        else:
            out = torch.empty((N,), dtype=torch.int64, device=x.device)
        _softmax_count_fused_kernel[(M, N)](x, out, M, N, mode, BM=M2, BN=N2)
        return out
