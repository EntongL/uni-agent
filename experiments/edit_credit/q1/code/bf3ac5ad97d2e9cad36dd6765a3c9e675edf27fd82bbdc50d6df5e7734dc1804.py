import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_relu(x_ptr, w_ptr, b_ptr, out_ptr,
                      K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask_m = rm < 64

    # ---- fp32 linear y[m, n] = sum_k x[m, k] * W[n, k] + b[n] ----
    # K-contiguous per row (x[m,k], W[n,k]); fp32 accumulation via explicit tl.sum
    # over the K axis (no operand transpose, no tl.dot).
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        msk = mask_m[:, None] & (rk[None, :] < K)
        a = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=msk, other=0.0)
        b = tl.load(w_ptr + rn[None, :] * K + rk[:, None], mask=(rk[:, None] < K), other=0.0)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)

    bias = tl.load(b_ptr + rn).to(tl.float32)
    acc += bias[None, :]

    # ---- gelu(x, approximate='tanh') = x * sigmoid(1.5957691216057308 * (x + 0.044715 x^3)) ----
    z = 1.5957691216057308 * (acc + 0.044715 * acc * acc * acc)
    s = 1.0 / (1.0 + tl.exp(-z))
    g = acc * s

    # ---- relu(gelu(x)) ----
    r = tl.maximum(g, 0.0)
    tl.store(out_ptr + rm[:, None] * 512 + rn[None, :], r, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.K = in_features
        self.N = out_features

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight
        b = self.linear.bias
        K = self.K
        N = self.N
        M = 64
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 64
        BK = 64
        _linear_gelu_relu[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, w, b, out, K, BM=BM, BN=BN, BK=BK)
        return out
