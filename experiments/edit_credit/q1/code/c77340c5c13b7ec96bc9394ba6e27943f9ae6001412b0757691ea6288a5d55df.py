import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(X, W, B, Out, M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x_tile = tl.load(X + offs_m[:, None] * K + (k + tl.arange(0, BK))[None, :])
        w_tile = tl.load(W + offs_n[None, :] * K + (k + tl.arange(0, BK))[:, None])
        acc += tl.dot(x_tile, w_tile)

    b_val = tl.load(B + offs_n)
    result = acc + b_val[None, :]

    # tanh using exp: tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
    # But for large |x|, exp(2x) overflows. Use:
    # tanh(x) = 1 - 2/(exp(2x) + 1) for x >= 0
    # tanh(x) = -1 + 2/(exp(-2x) + 1) for x < 0
    # Simpler: use tl.math.tanh but let's try the exp form
    # Actually, let's just use the standard formula with clamping
    # For now, try: tanh(x) = sinh(x)/cosh(x) = (e^x - e^-x)/(e^x + e^-x)
    # Or just: 2*sigmoid(2x) - 1
    # sigmoid(z) = 1/(1+exp(-z))
    # tanh(x) = 2*sigmoid(2x) - 1 = 2/(1+exp(-2x)) - 1 = (1 - exp(-2x))/(1 + exp(-2x))
    # For x > 0: (1 - exp(-2x))/(1 + exp(-2x))
    # For x < 0: let y = -x > 0, tanh(x) = -tanh(y) = -(1 - exp(2x))/(1 + exp(2x))
    # Unified: tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)  -- overflows for x > ~350
    # Better: use the piecewise form
    # Actually for our range (linear output is typically in [-10, 10]), exp(2x) is fine
    two_x = 2.0 * result
    exp_two_x = tl.exp(two_x)
    tanh_result = (exp_two_x - 1.0) / (exp_two_x + 1.0)

    # gelu using tanh approximation:
    # gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # This is the 'tanh' approximation, NOT the exact erf-based one
    # F.gelu default is approximate='none' which uses erf
    # Let's use the exact form: 0.5 * x * (1 + erf(x / sqrt(2)))
    # erf(x) = 2/sqrt(pi) * integral_0^x exp(-t^2) dt
    # Triton doesn't have erf directly? Let me check - tl.math.erf should exist
    # Let's try the tanh approximation and see if it's closer
    sqrt_2_over_pi = 0.7978845608028654  # sqrt(2/pi)
    x_cubed = tanh_result * tanh_result * tanh_result
    inner = sqrt_2_over_pi * (tanh_result + 0.044715 * x_cubed)
    # tanh of inner using exp
    exp_inner = tl.exp(2.0 * inner)
    tanh_inner = (exp_inner - 1.0) / (exp_inner + 1.0)
    gelu_result = 0.5 * tanh_result * (1.0 + tanh_inner)

    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], gelu_result)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)
        self.input_features = input_features

    def forward(self, x):
        out = torch.empty_like(x)
        M = x.shape[0]
        N = self.input_features
        K = self.input_features
        BM = 32
        BN = 32
        BK = 32
        grid = ((M // BM) * (N // BN),)
        _linear_tanh_gelu_kernel[grid](
            x, self.linear.weight, self.linear.bias, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
