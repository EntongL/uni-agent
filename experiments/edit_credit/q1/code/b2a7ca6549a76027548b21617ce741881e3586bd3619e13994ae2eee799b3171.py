import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_act_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                       M, N, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # weight stored (N, K): w[n, k]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + offs_n)
    acc = acc + bias[None, :]

    # ELU (alpha = 1.0): x if x > 0 else (exp(x) - 1)
    exp_x = tl.exp(acc)
    elu = tl.where(acc > 0, acc, (exp_x - 1.0))

    # Hardshrink (lambda = 0.5): 0 if |x| <= 0.5 else x
    out = tl.where(tl.abs(elu) > 0.5, elu, 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        K = in_features
        N = out_features
        bound = 1.0 / math.sqrt(K)
        w = torch.empty((N, K), dtype=torch.float32)
        w.uniform_(-bound, bound)
        b = torch.empty((N,), dtype=torch.float32)
        b.uniform_(-bound, bound)
        self.register_buffer("weight", w)
        self.register_buffer("bias", b)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        dev = x.device
        weight = self.weight.to(device=dev, dtype=x.dtype)
        bias = self.bias.to(device=dev, dtype=x.dtype)
        out = torch.empty((M, N), device=dev, dtype=x.dtype)

        BM = min(16, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        BK = min(32, triton.next_power_of_2(K))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_act_kernel[grid](x, weight, bias, out, M, N, K,
                                 BM=BM, BN=BN, BK=BK)
        return out
