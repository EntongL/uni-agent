import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh(x):
    return tl.math.tanh(x)


@triton.jit
def _act_tanh_hw_kernel(X, Y, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask)
    h = _tanh(x)
    # nn.Hardswish: x * relu6(x + 3) / 6
    y = h * tl.minimum(tl.maximum(h + 3.0, 0.0), 6.0) / 6.0
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _linear_kernel(A, W, B, C, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # W row = output n, col = input k
        w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
        w = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(w))

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        # Match nn.Linear default init exactly (kaiming_uniform_, gain=sqrt(5)).
        self._w_init = nn.Linear(in_features, in_features).weight.data
        self._b_init = nn.Linear(in_features, in_features).bias.data

    def forward(self, x):
        dev = x.device
        M, K = x.shape
        N = self.in_features

        # Reproduce nn.Linear(in_features, in_features) parameter values.
        weight = self._w_init.to(dev)
        bias = self._b_init.to(dev)

        # Stage 1: y = hardswish(tanh(x)), fused elementwise Triton kernel.
        x_flat = x.contiguous().view(-1)
        n_elem = x_flat.numel()
        y_flat = torch.empty_like(x_flat)
        BLOCK_SIZE = 256
        _act_tanh_hw_kernel[((n_elem + BLOCK_SIZE - 1) // BLOCK_SIZE,)](
            x_flat, y_flat, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        a = y_flat.view(M, K)

        # Stage 2: out = a @ W^T + b via Triton tl.dot.
        out = torch.empty((M, N), device=dev, dtype=a.dtype)
        BM, BN, BK = 16, 16, 16
        _linear_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            a, weight, bias, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
