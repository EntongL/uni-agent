import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                  N, M,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, N, BK):
        k_offs = k_start + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + offs_m[:, None] * N + k_offs[None, :],
                         mask=m_mask[:, None], other=0.0)
        w_tile = tl.load(w_ptr + offs_n[:, None] * N + k_offs[None, :],
                         mask=(offs_n < N)[:, None], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    bias = tl.load(b_ptr + offs_n, mask=(offs_n < N), other=0.0)
    linear_out = acc + bias[None, :]

    # Compute tanh using exp: tanh(x) = 1 - 2/(exp(2x) + 1)
    # This avoids tl.math.tanh which may use a different approximation
    e = tl.math.exp(linear_out * 2.0)
    tanh_out = (e - 1.0) / (e + 1.0)

    # Compute gelu using the tanh approximation which is closer to hardware:
    # gelu_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # But PyTorch default F.gelu uses erf, not tanh approx
    # Let's try: 0.5 * x * (1 + erf(x * sqrt(0.5)))
    # Compute erf via: erf(x) = 1 - erfc(x)
    # Or use the relationship: for the specific values we care about
    # Actually let's just try the direct erf approach but with a different formulation
    sqrt_half = 0.70710678118654752440
    # Use a polynomial approximation for erf that might match NPU hardware
    # erf(x) ~= 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x*x)
    # where t = 1/(1 + p*x), p = 0.3275911
    # This is the Abramowitz and Stegun approximation
    t_val = 1.0 / (1.0 + 0.3275911 * tl.abs(tanh_out) * sqrt_half)
    y = 1.0 - (((((1.061405429 * t_val - 1.453152027) * t_val + 1.421413741) * t_val
                 - 0.284496736) * t_val + 0.254829592) * t_val) * tl.math.exp(-tanh_out * tanh_out * 0.5)
    erf_val = tl.where(tanh_out >= 0, y, -y)
    gelu_out = 0.5 * tanh_out * (1.0 + erf_val)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :],
             gelu_out.to(out_ptr.dtype.element_ty),
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[1]
        M = x.shape[0]
        BM = 32
        BN = 32
        BK = 32
        grid = ((M // BM) * (N // BN),)
        _fused_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            N, M, BM=BM, BN=BN, BK=BK,
        )
        return out
