import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_linear_expm1_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # out[i][j] = expm1(silu(sum_k x[i][k] * W[j][k] + b[j]))
    # x: (M, K), W: (N, K), b: (N,)
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K, BK):
        a = tl.load(x_ptr + rm[:, None] * K + (k + tl.arange(0, BK))[None, :])  # (BM, BK)
        wchunk = tl.load(w_ptr + rn[None, :] * K + (k + tl.arange(0, BK))[:, None])  # (BK, BN)
        acc += tl.sum(a[:, :, None] * wchunk[None, :, :], axis=1)

    bias = tl.load(b_ptr + rn)
    res = acc + bias[None, :]
    silu = res * tl.sigmoid(res)
    out_val = tl.exp(silu) - 1.0
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], out_val)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        M, K = x.shape
        N = K
        grid = ((M // 8) * (N // 8),)
        _silu_linear_expm1_kernel[grid](x, self.linear.weight, self.linear.bias, out, M, N, K,
                                        BM=8, BN=8, BK=8)
        return out
