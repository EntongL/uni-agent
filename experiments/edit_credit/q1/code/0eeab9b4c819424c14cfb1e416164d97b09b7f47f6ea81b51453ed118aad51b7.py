import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (must be constexpr to be visible inside @jit kernels)
_LAMBDA = tl.constexpr(1.0507009873554804934193349852946)
_ALPHA = tl.constexpr(1.6732632423543772840177697317666)


@triton.jit
def _selu_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.where(x > 0.0, _LAMBDA * x, _LAMBDA * (tl.exp(x) - 1.0) * _ALPHA)
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _linear_kernel(X, W, B, Y,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # X: [M, K] selu-applied activations (row-major)
    # W: [N, K] linear weight (row-major), y = x @ W.T + b
    # B: [N]
    # Y: [M, N]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        # x block [BM, BK]
        x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # w block [BN, BK]
        w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
        w = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    b = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc = acc + b[None, :]

    # hardsigmoid: clip(x/6 + 0.5, 0, 1); hard_swish = x * hardsigmoid(x)
    hs = tl.maximum(tl.minimum(acc / 6.0 + 0.5, 1.0), 0.0)
    out = acc * hs

    out_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out.to(Y.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        bound = (1.0 / in_features) ** 0.5
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        dev = x.device
        selu_out = torch.empty_like(x)
        Ntot = M * K
        BLOCK = 1024
        grid_selu = (triton.cdiv(Ntot, BLOCK),)
        _selu_kernel[grid_selu](x, selu_out, Ntot, BLOCK=BLOCK)

        out = torch.empty((M, N), device=dev, dtype=x.dtype)
        BM = 32
        BN = 32
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_kernel[grid](selu_out, self.weight, self.bias, out,
                             M, N, K, BM=BM, BN=BN, BK=BK, num_warps=4)
        return out
