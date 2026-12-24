import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_linear_expm1_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BK: tl.constexpr,
):
    # out[i][j] = expm1(silu(sum_k x[i][k] * W[j][k] + b[j]))
    # x: (M, K), W: (N, K), b: (N,)
    # Each program handles one row of output (BM rows, all N cols)
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    rn = tl.arange(0, BK)  # BK == N

    # load x: (BM, BK)
    a = tl.load(x_ptr + rm[:, None] * K + rn[None, :])
    # load W: (BK, BK) -> W[j][k], we want (BK, BM) for broadcast
    # W is (N, K) = (BK, BK). W[j][k] at w_ptr + j*K + k
    # We need for each output col j and row i: sum_k x[i][k]*W[j][k]
    # Load W as (BK, BK): w[j][k]
    wmat = tl.load(w_ptr + rn[:, None] * K + rn[None, :])  # (BK, BK), wmat[j][k]

    # acc[i][j] = sum_k a[i][k] * wmat[j][k]
    # a: (BM, BK), wmat: (BK, BK)
    # a @ wmat^T -> (BM, BK)
    # But we can't use @. Do element-wise: a[i,k] * wmat[j,k], sum over k
    # broadcast: a (BM, BK) * wmat.T (BK, BK) -> need wmat.T
    # wmat.T[k][j] = wmat[j][k]
    # result[i][j] = sum_k a[i][k] * wmat[j][k]
    # = sum_k a[i][k] * wmat[j][k]
    # a (BM, BK) broadcast with wmat (BK, BK): a[:, k] * wmat[j, k]
    # (BM, BK) * (BK, BK) doesn't directly work.
    # a (BM, 1, BK) * wmat (1, BK, BK) -> (BM, BK, BK), sum over last -> (BM, BK)
    prod = a[:, None, :] * wmat[None, :, :]  # (BM, BK, BK)
    acc = tl.sum(prod, axis=2)  # (BM, BK)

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
        grid = (M // 16,)
        _silu_linear_expm1_kernel[grid](x, self.linear.weight, self.linear.bias, out, M, N, K,
                                        BM=16, BK=N)
        return out
