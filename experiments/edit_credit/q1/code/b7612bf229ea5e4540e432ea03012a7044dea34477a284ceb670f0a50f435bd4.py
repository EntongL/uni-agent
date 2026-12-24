import torch
import torch.nn as nn
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice


@triton.jit
def _linear_kernel(X, W, B, OUT,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(W + offs_n[None, :] * K + offs_k[:, None],
                    mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    out = acc.to(X.dtype.element_ty)
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], out,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _tan_clamp_kernel(X, OUT, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = libdevice.tan(x.to(tl.float32))
    lim = tl.full((BLOCK,), 0.5, dtype=tl.float32)
    y = tl.where(y < lim, y, lim)
    tl.store(OUT + offs, y.to(X.dtype.element_ty), mask=mask)


def _linear(x, w, b):
    M, K = x.shape
    N = w.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BM, BN, BK = 32, 32, 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _linear_kernel[grid](x, w, b, out, M, N, K, BM=BM, BN=BN, BK=BK)
    return out


def _tan_clamp(x):
    n = x.numel()
    out = torch.empty_like(x)
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    _tan_clamp_kernel[grid](x, out, n, BLOCK=BLOCK)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, input_size)

    def forward(self, x):
        h = _linear(x, self.fc1.weight, self.fc1.bias)
        h = _tan_clamp(h)
        out = _linear(h, self.fc2.weight, self.fc2.bias)
        return out
