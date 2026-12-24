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
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        # x: [M, K]
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # w: [N, K]
        w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    # bias: [N]
    b = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + b[None, :]

    acc = tl.maximum(acc, min_value)
    acc = tl.math.pow(acc, exponent)

    out = tl.reshape(acc, (BM * BN,))
    out_mask = (offs_m[:, None] * N + offs_n[None, :]) < M * N
    out_mask = tl.reshape(out_mask, (BM * BN,))
    out_offs = pid_m * BM * N + pid_n * BN + tl.arange(0, BM * BN)
    tl.store(out_ptr + out_offs, out, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent, min_value):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.exponent = exponent
        self.min_value = min_value
        # nn.Linear provides weight [out, in] and bias [out]
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        with torch.no_grad():
            # match nn.Linear init: kaiming_uniform a=sqrt(5)
            bound = (1.0 / in_features) ** 0.5
            torch.empty(out_features, in_features).uniform_(-bound, bound, out=self.weight)
            torch.empty(out_features).uniform_(-bound, bound, out=self.bias)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM, BN, BK = 64, 64, 64
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _linear_clamp_min_pow_kernel[grid](
            x, self.weight, self.bias, out,
            M, N, K,
            self.exponent, self.min_value,
            BM=BM, BN=BN, BK=BK,
        )
        return out
