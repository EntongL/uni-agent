import torch
import torch.nn as nn
import triton
import triton.language as tl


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
    mask2d = mask_m[:, None] & mask_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        mask_k = rk < K
        a = tl.load(x_ptr + rm[:, None] * K + rk[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(w_ptr + rn[None, :] * K + rk[:, None],
                    mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)

    bias = tl.load(b_ptr + rn, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc.to(tl.float32) + bias[None, :]
    # exact GELU via identity  x*Phi(x) = 0.5*x*(1+erf(x/sqrt(2)))
    inv_sqrt2: tl.constexpr = 0.70710678118654752440
    acc = 0.5 * acc * (1.0 + tl.math.erf(acc * inv_sqrt2))
    acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + rm[:, None] * N + rn[None, :],
             acc.to(out_ptr.dtype.element_ty), mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 64
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_gelu_relu[grid](x, w, b, out, M, K, N, BM=BM, BN=BN, BK=BK)
        return out
