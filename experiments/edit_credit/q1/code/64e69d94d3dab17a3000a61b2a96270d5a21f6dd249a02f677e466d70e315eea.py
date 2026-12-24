import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, y_ptr,
                         M, N, R,
                         BLOCK_R: tl.constexpr):
    # one program handles one (m, n) row of length R, softmax over N dim
    pid = tl.program_id(0)
    r0 = pid // (M * N)
    mn = pid % (M * N)
    m = mn // N
    n = mn % N

    offs_r = tl.arange(0, BLOCK_R)
    base = m * N * R + n * R
    row_max = tl.full((), float('-inf'), tl.float32)
    row_sum = tl.zeros((BLOCK_R,), dtype=tl.float32)

    for r in range(0, R, BLOCK_R):
        ridx = r + offs_r
        mask = ridx < R
        x = tl.load(x_ptr + base + ridx, mask=mask, other=0.0).to(tl.float32)
        t = tl.tanh(x)
        row_max = tl.maximum(row_max, tl.max(t, 0))

    for r in range(0, R, BLOCK_R):
        ridx = r + offs_r
        mask = ridx < R
        x = tl.load(x_ptr + base + ridx, mask=mask, other=0.0).to(tl.float32)
        t = tl.tanh(x)
        e = tl.exp(t - row_max)
        row_sum += tl.where(mask, e, 0.0)

    ssum = tl.sum(row_sum, 0)
    for r in range(0, R, BLOCK_R):
        ridx = r + offs_r
        mask = ridx < R
        x = tl.load(x_ptr + base + ridx, mask=mask, other=0.0).to(tl.float32)
        t = tl.tanh(x)
        e = tl.exp(t - row_max)
        y = e / ssum
        tl.store(y_ptr + base + ridx, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _tanh_softmax_2d_kernel(x_ptr, y_ptr,
                            S, R,
                            BLOCK_S: tl.constexpr):
    # row-major [S, R], softmax over dim0 (size S), per column j
    j = tl.program_id(0)
    offs_s = tl.arange(0, BLOCK_S)
    base = j
    stride = R
    row_max = tl.full((), float('-inf'), tl.float32)
    row_sum = tl.zeros((BLOCK_S,), dtype=tl.float32)
    for s in range(0, S, BLOCK_S):
        sidx = s + offs_s
        mask = sidx < S
        x = tl.load(x_ptr + base + sidx * stride, mask=mask, other=0.0).to(tl.float32)
        t = tl.tanh(x)
        row_max = tl.maximum(row_max, tl.max(t, 0))
    for s in range(0, S, BLOCK_S):
        sidx = s + offs_s
        mask = sidx < S
        x = tl.load(x_ptr + base + sidx * stride, mask=mask, other=0.0).to(tl.float32)
        t = tl.tanh(x)
        e = tl.exp(t - row_max)
        row_sum += tl.where(mask, e, 0.0)
    ssum = tl.sum(row_sum, 0)
    for s in range(0, S, BLOCK_S):
        sidx = s + offs_s
        mask = sidx < S
        x = tl.load(x_ptr + base + sidx * stride, mask=mask, other=0.0).to(tl.float32)
        t = tl.tanh(x)
        e = tl.exp(t - row_max)
        y = e / ssum
        tl.store(y_ptr + base + sidx * stride, y.to(y_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 4:
            M, N, H, W = shape
            R = H * W
            out = torch.empty_like(x)
            _tanh_softmax_kernel[(M * N,)](x, out, M, N, R, BLOCK_R=1024)
            return out
        elif x.dim() == 2:
            S, R = x.shape
            out = torch.empty_like(x)
            _tanh_softmax_2d_kernel[(R,)](x, out, S, R, BLOCK_S=1024)
            return out
        else:
            return torch.softmax(torch.tanh(x), dim=1)
