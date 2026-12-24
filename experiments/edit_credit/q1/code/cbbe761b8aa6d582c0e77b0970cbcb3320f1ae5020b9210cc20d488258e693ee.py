import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_linear_kernel(X, W, B, OUT,
                                 M, N, K,
                                 BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
                                 BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M

    # softmax + clamp over K for each row (K fits in one power-of-2 block)
    offs_k = tl.arange(0, BLOCK_K)
    k_mask = offs_k < K
    x = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                mask=m_mask[:, None] & k_mask[None, :], other=0.0)
    xmax = tl.max(x, axis=1)
    expx = tl.exp(x - xmax[:, None])
    denom = tl.sum(expx, axis=1)
    sm = expx / denom[:, None]
    sm = tl.maximum(sm, 0.0)

    # GEMM over N in chunks; each partial product is a 2D [BLOCK_M, BLOCK_N]
    # tensor accumulated over the K loop, well under any buffer limit.
    offs_kc = tl.arange(0, BLOCK_K)
    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_ks = k0 + tl.arange(0, BLOCK_K)
            wmask = n_mask[:, None] & (offs_ks[None, :] < K)
            w = tl.load(W + offs_n[:, None] * K + offs_ks[None, :],
                        mask=wmask, other=0.0)
            acc += tl.sum(sm[:, None, :] * w[None, :, :], axis=2)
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
        BK = 1024
        BM = min(triton.next_power_of_2(M), 16)
        BN = 32
        grid = (triton.cdiv(M, BM),)
        _softmax_clamp_linear_kernel[grid](x, W, B, out, M, N, K,
                                           BLOCK_M=BM, BLOCK_K=BK, BLOCK_N=BN)
        return out


num_classes = 1000


def get_inputs():
    x = torch.randn(64, 1024)
    return [x]


def get_init_inputs():
    return [num_classes]
