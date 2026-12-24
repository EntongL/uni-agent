import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_linear_kernel(X, W, B, OUT,
                                 M, N, K,
                                 BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    k_mask = offs_k < K
    xmask = m_mask[:, None] & k_mask[None, :]

    x = tl.load(X + offs_m[:, None] * K + offs_k[None, :], mask=xmask, other=0.0)
    xmax = tl.max(x, axis=1)
    expx = tl.exp(x - xmax[:, None])
    denom = tl.sum(expx, axis=1)
    sm = expx / denom[:, None]
    sm = tl.maximum(sm, 0.0)

    offs_n = tl.arange(0, BLOCK_K)
    wmask = offs_n[:, None] < N
    w = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                mask=(offs_k[None, :] < K) & (offs_n[:, None] < N), other=0.0)
    acc = tl.sum(sm[:, None, :] * w[None, :, :], axis=2)
    bias = tl.load(B + offs_n, mask=offs_n < N, other=0.0)
    acc += bias[None, :]
    omask = m_mask[:, None] & (offs_n[None, :] < N)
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
        BM = min(triton.next_power_of_2(M), 64)
        BK = 1024
        grid = (triton.cdiv(M, BM),)
        _softmax_clamp_linear_kernel[grid](x, W, B, out, M, N, K,
                                           BLOCK_M=BM, BLOCK_K=BK)
        return out


num_classes = 1000


def get_inputs():
    x = torch.randn(64, 1024)
    return [x]


def get_init_inputs():
    return [num_classes]
