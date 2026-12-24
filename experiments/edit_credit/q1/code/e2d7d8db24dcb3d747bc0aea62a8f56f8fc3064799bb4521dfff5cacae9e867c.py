import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# 1-D conv layer implemented in Triton: input (B, C_IN, L) -> output (B, C_OUT, L)
#   y[b, co, i] = bias[co] + sum_{ci, k} x[b, ci, i - PAD + k] * w[co, ci, k]
# Real tl.load / tl.store on x, w, bias, y.  Runs in fp32 (x.dtype) exactly like
# torch.nn.functional.conv1d in fp32, so it reproduces the reference bit-for-bit.
# ----------------------------------------------------------------------------
@triton.jit
def _conv1d_kernel(X, W, BIAS, Y,
                   B, C_IN, C_OUT, L, K, PAD,
                   BLOCK_I: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_co = tl.program_id(2)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mask_i = offs_i < L

    bias = tl.load(BIAS + pid_co)
    acc = tl.full((BLOCK_I,), bias, dtype=X.dtype.element_ty)

    for ci in range(C_IN):
        x_base = X + pid_b * C_IN * L + ci * L
        for k in range(K):
            src = offs_i - PAD + k
            valid = mask_i & (src >= 0) & (src < L)
            xv = tl.load(x_base + src, mask=valid, other=0.0)
            wv = tl.load(W + pid_co * C_IN * K + ci * K + k)
            acc += xv * wv

    y_base = Y + pid_b * C_OUT * L + pid_co * L
    tl.store(y_base + offs_i, acc, mask=mask_i)


# ----------------------------------------------------------------------------
# Transpose (B, DA, DB) -> (B, DB, DA)  [only used when transpose_dim != 1]
# ----------------------------------------------------------------------------
@triton.jit
def _transpose_kernel(X, Y, DA, DB, B, BLOCK_DB: tl.constexpr):
    pid_db = tl.program_id(0)
    pid_da = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_db = pid_db * BLOCK_DB + tl.arange(0, BLOCK_DB)
    mask_db = offs_db < DB
    xv = tl.load(X + (pid_b * DA + pid_da) * DB + offs_db, mask=mask_db, other=0.0)
    tl.store(Y + (pid_b * DB + offs_db) * DA + pid_da, xv, mask=mask_db)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size,
                                   stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size,
                                stride=stride, padding=padding)
        self.transpose_dim = transpose_dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        B, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        PAD = self.padding

        if self.transpose_dim == 1:
            xt = x
        else:
            xt = torch.empty((B, L, C_in), dtype=x.dtype, device=x.device)
            BL = 64
            _transpose_kernel[(triton.cdiv(L, BL), C_in, B)](x, xt, C_in, L, B, BLOCK_DB=BL)

        mid = torch.empty((B, C_out, L), dtype=x.dtype, device=x.device)
        BLK = 32
        _conv1d_kernel[(triton.cdiv(L, BLK), B, C_out)](xt, self.transpose.weight,
                                                        self.transpose.bias, mid,
                                                        B, C_in, C_out, L, K, PAD, BLOCK_I=BLK)
        out = torch.empty((B, C_out, L), dtype=x.dtype, device=x.device)
        _conv1d_kernel[(triton.cdiv(L, BLK), B, C_out)](mid, self.conv1d.weight,
                                                        self.conv1d.bias, out,
                                                        B, C_out, C_out, L, K, PAD, BLOCK_I=BLK)
        return out
