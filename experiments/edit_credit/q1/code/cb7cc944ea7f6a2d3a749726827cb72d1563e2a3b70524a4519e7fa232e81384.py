import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_linear_kernel(X, W, B, OUT,
                                 M, N, K,
                                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    # softmax + clamp over K for this m-block (row-wise; K is 1024, loop in BK)
    x_max = tl.full((BM,), float("-inf"), dtype=tl.float32)
    x_sum = tl.zeros((BM,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        x = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=float("-inf"))
        x_max = tl.maximum(x_max, tl.max(x, axis=1))
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        x = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=float("-inf"))
        e = tl.exp(x - x_max[:, None])
        x_sum += tl.sum(e, axis=1)
    inv = 1.0 / x_sum

    # GEMM over K in BK chunks; outer product is a tiny [BM, BN] tensor.
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        x = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=float("-inf"))
        w = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        e = tl.exp(x - x_max[:, None]) * inv[:, None]
        e = tl.maximum(e, 0.0)
        # outer product: [BM,1,1]*[1,BN,1]*[1,1,BK] -> [BM,BN,BK] -> sum over BK
        acc += tl.sum(e[:, None, :] * w[None, :, :], axis=2)

    bias = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    omask = m_mask[:, None] & n_mask[None, :]
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], acc, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        W = self.fc.weight
        B = self.fc.bias
        N = W.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM, BN, BK = 4, 4, 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _softmax_clamp_linear_kernel[grid](x, W, B, out, M, N, K,
                                           BM=BM, BN=BN, BK=BK)
        return out


num_classes = 1000


def get_inputs():
    x = torch.randn(64, 1024)
    return [x]


def get_init_inputs():
    return [num_classes]
