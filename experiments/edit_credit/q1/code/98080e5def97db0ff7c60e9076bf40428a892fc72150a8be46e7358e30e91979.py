import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_pow_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    exponent, min_value,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # x: [M, K] input, w: [N, K] weight (Linear), b: [N] bias, out: [M, N]
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        kmask = (offs_k + k * BK) < K
        a = tl.load(x_ptrs, mask=mask_m[:, None] & kmask[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=kmask[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BK * stride_xk
        w_ptrs += BK * stride_wk

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    acc = tl.maximum(acc, min_value)
    if exponent == 2:
        acc = acc * acc
    else:
        acc = tl.exp(exponent * tl.log(acc))

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent, min_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.exponent = exponent
        self.min_value = min_value

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
        M, K = x.shape
        N = weight.shape[0]
        BM, BN, BK = 64, 64, 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _linear_clamp_pow_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            self.exponent, self.min_value,
            BM=BM, BN=BN, BK=BK,
        )
        return out
