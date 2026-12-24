import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(X, W, B, OUT,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                        EVEN_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        if EVEN_K:
            a = tl.load(x_ptrs)
            b = tl.load(w_ptrs)
        else:
            kmask = offs_k < K
            a = tl.load(x_ptrs, mask=kmask[None, :], other=0.0)
            b = tl.load(w_ptrs, mask=kmask[:, None], other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n)
    y = acc + bias[None, :]
    y = tl.math.tanh(y)
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y.to(OUT.dtype.element_ty))


def _linear_tanh(x, weight, bias):
    M, K = x.shape
    N = weight.shape[0]
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    BM = 32
    BN = 32
    BK = 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _linear_tanh_kernel[grid](x, weight, bias, y, M, N, K,
                              BM=BM, BN=BN, BK=BK, EVEN_K=(K % BK == 0))
    return y


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        # Real Triton kernel computes Linear + tanh.
        y = _linear_tanh(x, self.linear.weight, self.linear.bias)
        # Global sort over the whole (flattened) tensor; reference returns
        # only the sorted values.
        return torch.sort(y).values
