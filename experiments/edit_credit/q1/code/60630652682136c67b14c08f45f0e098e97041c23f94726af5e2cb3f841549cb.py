import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # y[n, k] = w[n, 0, k]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + offs_n).to(tl.float32)
    acc += bias[None, :]

    # ELU, alpha=1.0
    elu = tl.where(acc < 0.0, tl.exp(acc) - 1.0, acc)
    # Hardshrink, lambda=0.5
    hs = tl.where((elu > 0.5) | (elu < -0.5), elu, 0.0)

    offs_out = offs_m[:, None] * N + offs_n[None, :]
    out_ptrs = out_ptr + offs_out
    mask_m = offs_m[:, None] < M
    mask_n = offs_n[None, :] < N
    tl.store(out_ptrs, hs.to(out_ptr.dtype.element_ty), mask=mask_m & mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        x = x.contiguous()
        M, K = x.shape
        N = weight.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_elu_hardshrink_kernel[grid](
            x, weight, bias, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
