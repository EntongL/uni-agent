import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_tanh_hsw_linear_kernel(X, W, B, C,
                                  M, N, K,
                                  BLOCK_SIZE_M: tl.constexpr,
                                  BLOCK_SIZE_N: tl.constexpr,
                                  BLOCK_SIZE_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_SIZE_K):
        offs_k = k + tl.arange(0, BLOCK_SIZE_K)
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None], other=0.0).to(tl.float32)
        # elementwise tanh then hardswish, fused in-register
        t = tl.math.tanh(a)
        relu6 = tl.maximum(tl.minimum(t + 3.0, 6.0), 0.0)
        act = t * relu6 / 6.0
        b = tl.load(W + offs_n[None, :] * K + offs_k[:, None],
                    mask=mask_n[None, :], other=0.0).to(tl.float32)
        acc += tl.dot(act, b)

    bias_val = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bias_val[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.tanh = nn.Tanh()
        self.hardswish = nn.Hardswish()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.in_features
        W = self.linear.weight
        b = self.linear.bias

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM = 16
        BN = 64
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_tanh_hsw_linear_kernel[grid](
            x, W, b, out, M, N, K,
            BLOCK_SIZE_M=BM, BLOCK_SIZE_N=BN, BLOCK_SIZE_K=BK)

        return out
