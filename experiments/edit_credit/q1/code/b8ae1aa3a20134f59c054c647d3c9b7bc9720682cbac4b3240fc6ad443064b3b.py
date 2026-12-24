import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_relu_kernel(
    A_ptr, W_ptr, B_ptr, C_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_k[:, None] + offs_n[None, :] * K

    acc = tl.zeros((BM, BN), dtype=A_ptr.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, w)
        a_ptrs += BK
        w_ptrs += BK * N

    b = tl.load(B_ptr + offs_n, mask=n_mask, other=0.0)
    acc += b

    accf = acc.to(tl.float32)
    # GELU tanh approximation (matches torch default)
    sqrt2_over_pi = tl.full((), 0.7978845608028654, dtype=tl.float32)
    t = sqrt2_over_pi * (accf + 0.044715 * accf * accf * accf)
    # tanh(x) = 2*sigmoid(2x)-1
    e = tl.exp(-2.0 * t)
    th = (1.0 - e) / (1.0 + e)
    g = 0.5 * accf * (1.0 + th)
    # ReLU
    out = tl.maximum(g, 0.0)

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, out.to(C_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        weight = torch.empty(out_features, in_features)
        bias = torch.empty(out_features)
        nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
        fan_in = in_features
        bound = 1.0 / math.sqrt(fan_in)
        nn.init.uniform_(bias, -bound, bound)
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1, self.in_features)
        M, K = x2.shape
        N = self.out_features
        x2 = x2.contiguous()
        out = torch.empty((M, N), dtype=x2.dtype, device=x2.device)
        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gelu_relu_kernel[grid](
            x2, self.weight, self.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out.reshape(orig_shape)
