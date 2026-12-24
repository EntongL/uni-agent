import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_taylor_erf(z):
    # z = 0.7978845608028654 * (z0 + 0.044715 z0^3), exact tanh-GELU identity
    z2 = z * z
    # Horner: 1 + 0.044715*z2 + (-0.0130925 + (-0.00210837 + 0.00020590*z2)*z2)*z2
    p = 0.00020590 * z2
    p = p * z2 - 0.00210837
    p = p * z2 - 0.0130925
    p = p * z2 + 0.044715
    p = p * z2 + 1.0
    return z * p


@triton.jit
def _linear_gelu_relu(x_ptr, w_ptr, b_ptr, out_ptr,
                      M, K, N,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        a = tl.load(x_ptr + rm[:, None] * K + rk[None, :],
                    mask=mask_m[:, None] & (rk[None, :] < K), other=0.0)
        b = tl.load(w_ptr + rn[None, :] * K + rk[:, None],
                    mask=(rk[:, None] < K) & mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)

    bias = tl.load(b_ptr + rn, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    # F.gelu(x, approximate='none') = 0.5*x*(1+erf(x/sqrt2)); F.relu(gelu(x)) = max(0, gelu(x))
    z0 = acc * 0.70710678118654752
    z = 0.79788456080286536 * (z0 + 0.044715 * z0 * z0 * z0)
    p = _gelu_taylor_erf(z)
    gelu = 0.5 * acc * (1.0 + p)
    relu = tl.maximum(gelu, 0.0)

    out = relu.to(x_ptr.dtype.element_ty)
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], out,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 64
        BN = 64
        BK = 64
        _linear_gelu_relu[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, w, b, out, M, K, N, BM=BM, BN=BN, BK=BK)
        return out
