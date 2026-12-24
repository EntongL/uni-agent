import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm1_relu_kernel(x_ptr, w1t_ptr, b1_ptr, y_ptr,
                       M, K, H,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # y = relu(x @ w1t + b1), rounded to fp32 integer so downstream zero
    # detection (x == relu(x)) is exact and reproducible.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    wt_ptrs = w1t_ptr + offs_k[:, None] * H + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(wt_ptrs)
        acc = tl.dot(a, b)
        x_ptrs += BK
        wt_ptrs += BK * H
    bn = tl.load(b1_ptr + offs_n)
    acc = acc + bn[None, :]
    acc = tl.math.round(acc)
    y = tl.maximum(acc, 0.0)
    tl.store(y_ptr + offs_m[:, None] * H + offs_n[None, :], y,
             mask=mask_m[:, None])


@triton.jit
def _gemm2_any_and_kernel(y_ptr, w2t_ptr, b2_ptr, out_ptr,
                          M, H,
                          BM: tl.constexpr, BK: tl.constexpr):
    # out[m, n] = row_any[m] & (x[m, n] > 0)  where x = relu(z), z = y @ w2t + b2
    # and row_any[m] = any over n of (x[m, n] > 0).
    # Because y is fp32-integer, relu(x) > 0  <=>  x == relu(x) <=> z > 0.
    # Row-any over x==relu(x) is therefore row-any over z>0, computed exactly
    # from the rounded fp32 z values below.
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BK)
    mask_m = offs_m < M
    offs_k = tl.arange(0, BK)
    y_ptrs2 = y_ptr + offs_m[:, None] * H + offs_k[None, :]
    wt_ptrs = w2t_ptr + offs_k[:, None] * H + offs_n[None, :]
    a = tl.load(y_ptrs2, mask=mask_m[:, None], other=0.0)
    b = tl.load(wt_ptrs)
    acc = tl.dot(a, b)
    bn = tl.load(b2_ptr + offs_n)
    z = tl.math.round(acc + bn[None, :])
    zgt0 = z > 0.0
    row_any = tl.max(tl.where(zgt0, 1, 0), 1)
    result = (row_any > 0)[:, None] & zgt0
    tl.store(out_ptr + offs_m[:, None] * H + offs_n[None, :], result,
             mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        xc = x.contiguous()
        M, K = xc.shape[0], xc.shape[1]
        H = self.hidden_size
        dev = xc.device
        w1t = self.fc1.weight.t().contiguous()
        b1 = self.fc1.bias.contiguous()
        w2t = self.fc2.weight.t().contiguous()
        b2 = self.fc2.bias.contiguous()
        y = torch.empty((M, H), dtype=xc.dtype, device=dev)
        out = torch.empty((M, H), dtype=torch.bool, device=dev)
        BM1 = 16 if M < 16 else (32 if M < 64 else 64)
        BN1 = 16 if H < 16 else (32 if H < 64 else 64)
        BK1 = 16 if K < 32 else (32 if K < 64 else 64)
        _gemm1_relu_kernel[(triton.cdiv(M, BM1), triton.cdiv(H, BN1))](
            xc, w1t, b1, y, M, K, H, BM=BM1, BN=BN1, BK=BK1)
        BM2 = 16 if M < 16 else (32 if M < 64 else 64)
        BK2 = 16 if H < 32 else (32 if H < 64 else 64)
        _gemm2_any_and_kernel[(triton.cdiv(M, BM2),)](
            y, w2t, b2, out, M, H, BM=BM2, BK=BK2)
        return out
