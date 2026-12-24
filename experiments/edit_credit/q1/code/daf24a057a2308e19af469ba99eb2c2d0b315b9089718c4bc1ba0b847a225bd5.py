import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_min_pow_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    exponent, min_value,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # x: [M, K] row-major
    # w: [N, K] row-major (nn.Linear weight)
    # b: [N]
    # out: [M, N]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # w is [N, K]; we want w[n, k]
        bmat = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                       mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, bmat)

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += bias[None, :]

    acc = tl.maximum(acc, min_value)
    # pow with integer exponent via repeated multiplication
    result = tl.full((BM, BN), 1.0, dtype=tl.float32)
    for _ in range(exponent):
        result = result * acc
    out = result.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent, min_value):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.exponent = int(exponent)
        self.min_value = float(min_value)
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        x = x.contiguous()
        w = self.linear.weight  # [N, K]
        b = self.linear.bias    # [N]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 32
        BN = 32
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_clamp_min_pow_kernel[grid](
            x, w, b, out,
            M, N, K,
            self.exponent, self.min_value,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )
        return out
