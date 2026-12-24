import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hs_kernel(X, A, TOTAL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL
    x = tl.load(X + offs, mask=mask)
    # tanh (fp32, matches nn.Tanh)
    e = tl.exp(x)
    t = (e - 1.0) / (e + 1.0)
    # hardswish: x * relu6(x + 3) / 6
    r = tl.maximum(t + 3.0, 0.0)
    r = tl.minimum(r, 6.0)
    y = t * r / 6.0
    tl.store(A + offs, y, mask=mask)


@triton.jit
def _gemm_bias_kernel(A, W, BIAS, OUT,
                      M, N, K,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None] & (offs_k[None, :] < K), other=0.0).to(tl.float32)
        w = tl.load(w_ptrs, mask=mask_n[None, :] & (offs_k[:, None] < K), other=0.0).to(tl.float32)
        acc = tl.dot(a, w, acc, input_precision="ieee")
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(BIAS + offs_n).to(tl.float32)
    acc = acc + bias[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


def _forward_triton(self, x):
    x2 = x.contiguous()
    M, K = x2.shape
    N = self.linear.out_features
    numel = M * K
    f32 = torch.float32

    BLOCK_EW = 1024
    a1d = torch.empty((numel,), device=x2.device, dtype=f32)
    _tanh_hs_kernel[(triton.cdiv(numel, BLOCK_EW),)](
        x2, a1d, numel, BLOCK_SIZE=BLOCK_EW, num_warps=4,
    )
    a = a1d.view(M, K)

    W = self.linear.weight
    bias = self.linear.bias
    out = torch.empty((M, N), device=x2.device, dtype=f32)

    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _gemm_bias_kernel[grid](
        a, W, bias, out, M, N, K,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        return _forward_triton(self, x)
