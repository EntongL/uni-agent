import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gemm_tanh_gelu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                           M, N, K,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """y[m, n] = gelu(tanh(x[m,:] @ W[n,:]^T + b[n])).

    Fused GEMM + tanh + GELU. Weight is stored as (N, K) in nn.Linear layout.
    tanh is written in erf form since tl.tanh is unavailable here:
        tanh(z) = erf(z * 0.7071067811865475) / erf(0.7071067811865475)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    # tanh via erf, then GELU (erf form, matching torch.nn.functional.gelu default).
    sqrt_half = 0.7071067811865475
    t = tl.erf(acc * sqrt_half) / tl.erf(sqrt_half)
    h = t * 0.5 * (1.0 + tl.erf(t * sqrt_half))

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, h, mask=m_mask[:, None] & n_mask[None, :])


def _xavier_glorot_init(out_features, in_features, seed):
    """Deterministic Xavier-uniform init, matches nn.Linear's default."""
    g = torch.Generator().manual_seed(seed)
    w = torch.empty((out_features, in_features))
    bound = math.sqrt(6.0 / (in_features + out_features))
    w.uniform_(-bound, bound, generator=g)
    return w


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        in_features = input_features
        out_features = input_features
        self._out_features = out_features

        # Deterministic weight/bias init so the module is device-agnostic.
        # These are buffers; model.npu(device) relocates them with the module.
        w = _xavier_glorot_init(out_features, in_features, 20261210)
        g = torch.Generator().manual_seed(7)
        b = torch.empty((out_features,))
        bound = 1.0 / math.sqrt(in_features)
        b.uniform_(-bound, bound, generator=g)

        self.register_buffer("weight", w)
        self.register_buffer("bias", b)

    def forward(self, x):
        x = x.contiguous()
        x = x.to(torch.float32)
        M, K = x.shape
        N = self._out_features

        y = torch.empty((M, N), dtype=torch.float32, device=x.device)

        BM = min(128, max(16, triton.next_power_of_2(M)))
        BN = min(128, max(16, triton.next_power_of_2(N)))
        BK = min(64, max(16, triton.next_power_of_2(K)))

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_tanh_gelu_kernel[grid](x, self.weight, self.bias, y, M, N, K,
                                     BM=BM, BN=BN, BK=BK)

        return y
