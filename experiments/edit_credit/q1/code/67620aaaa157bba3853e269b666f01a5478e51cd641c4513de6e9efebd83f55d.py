import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_hw_kernel(X, Y, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask)
    # tanh
    t = tl.math.tanh(x)
    # hardswish: x * clamp(x + 3, 0, 6) / 6
    h = t * tl.clamp(t + 3.0, 0.0, 6.0) / 6.0
    tl.store(Y + offs, h, mask=mask)


@triton.jit
def _linear_kernel(X, W, B, Out, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = W + offs_n[None, :] * K + offs_k[:, None]
        a = tl.load(a_ptrs, mask=offs_m[:, None] < M, other=0.0)
        b = tl.load(b_ptrs, mask=offs_n[None, :] < N, other=0.0)
        acc = tl.dot(a, b, acc)
    bias = tl.load(B + offs_n, mask=offs_n < N, other=0.0)
    acc += bias[None, :]
    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=offs_m[:, None] < M)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = in_features
        w = torch.empty(self.out_features, in_features)
        torch.nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        self.weight = nn.Parameter(w)
        b = torch.empty(self.out_features)
        torch.nn.init.uniform_(b, -1.0 / math.sqrt(in_features), 1.0 / math.sqrt(in_features))
        self.bias = nn.Parameter(b)

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1, x.shape[-1])
        M, K = x2.shape
        N = self.out_features
        hw = torch.empty_like(x2)
        n_elem = M * K
        BLOCK_SIZE = 1024
        _tanh_hw_kernel[(triton.cdiv(n_elem, BLOCK_SIZE),)](x2, hw, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        out = torch.empty(M, N, device=x.device, dtype=x.dtype)
        BM = min(64, max(16, triton.next_power_of_2(M)))
        BN = min(64, max(16, triton.next_power_of_2(N)))
        BK = min(64, max(16, triton.next_power_of_2(K)))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_kernel[grid](hw, self.weight, self.bias, out, M, N, K,
                             BM=BM, BN=BN, BK=BK)
        return out.reshape(orig_shape)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [128]
