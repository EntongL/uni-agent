import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr, M, K, N,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        x_ptrs = x_ptr + (offs_m[:, None] * K) + (k + offs_k)[None, :]
        w_ptrs = w_ptr + (offs_n[None, :] * K) + (k + offs_k)[:, None]
        x = tl.load(x_ptrs, mask=(offs_m[:, None] < M), other=0.0)
        w = tl.load(w_ptrs, mask=(offs_n[None, :] < N), other=0.0)
        acc += tl.dot(x, w)
    bias = tl.load(b_ptr + offs_n)
    acc += bias[None, :]
    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def _clamp_log_softmax_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N

    # Pass 1: max of clamped row values.
    x_max = tl.full((), float("-inf"), dtype=tl.float32)
    offs = 0
    while offs < N:
        cols = offs + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        vals = tl.load(x_ptr + base + cols, mask=mask, other=float("-inf")).to(tl.float32)
        vals = tl.maximum(vals, 0.0)
        vals = tl.minimum(vals, 1.0)
        x_max = tl.maximum(x_max, tl.max(vals, 0))
        offs += BLOCK_SIZE

    # Pass 2: logsumexp of clamped row values.
    lse = tl.full((), 0.0, dtype=tl.float32)
    offs = 0
    while offs < N:
        cols = offs + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        vals = tl.load(x_ptr + base + cols, mask=mask, other=float("-inf")).to(tl.float32)
        vals = tl.maximum(vals, 0.0)
        vals = tl.minimum(vals, 1.0)
        lse = lse + tl.sum(tl.exp(vals - x_max), 0)
        offs += BLOCK_SIZE
    log_lse = x_max + tl.log(lse)

    # Pass 3: write clamp(x) - log_lse.
    offs = 0
    while offs < N:
        cols = offs + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        vals = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        vals = tl.maximum(vals, 0.0)
        vals = tl.minimum(vals, 1.0)
        res = vals - log_lse
        tl.store(out_ptr + base + cols, res, mask=mask)
        offs += BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        M = x.size(0)
        K = x.size(1)
        N = self.out_features
        x = x.contiguous()
        w = self.linear.weight
        b = self.linear.bias
        lin = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        _linear_kernel[(M // BLOCK_M, N // BLOCK_N)](x, w, b, lin, M, K, N,
                                                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        out = torch.empty_like(lin)
        BLOCK_SIZE = 128
        _clamp_log_softmax_kernel[(M,)](lin, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
