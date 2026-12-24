import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_gemm_glu_kernel(
    X, W, B, Out,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    rm_mask = rm < M
    rn_mask = rn < N

    # W has shape [N, K]; Y[:, n] = sum_k sin(X[m,k]) * W[n,k] + B[n]
    # first half of n is the "a" branch, second half is the "b" branch (GLU).
    n2 = rn + N // 2

    acc_a = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    acc_b = tl.zeros((BM, BN), dtype=X.dtype.element_ty)

    for k in tl.range(0, K, BK):
        rk = k + tl.arange(0, BK)
        x = tl.load(X + rm[:, None] * K + rk[None, :],
                    mask=rm_mask[:, None], other=0.0)
        xs = tl.sin(x)
        wa = tl.load(W + rn[:, None] * K + rk[None, :],
                     mask=rn_mask[:, None], other=0.0)
        wb = tl.load(W + n2[:, None] * K + rk[None, :],
                     mask=rn_mask[:, None], other=0.0)
        acc_a += tl.dot(xs, tl.trans(wa))
        acc_b += tl.dot(xs, tl.trans(wb))

    ba = tl.load(B + rn, mask=rn_mask, other=0.0)
    bb = tl.load(B + n2, mask=rn_mask, other=0.0)
    y_a = acc_a + ba[None, :]
    y_b = acc_b + bb[None, :]
    out = y_a * tl.sigmoid(y_b)

    out_ptrs = Out + rm[:, None] * (N // 2) + rn[None, :]
    tl.store(out_ptrs, out, mask=rm_mask[:, None] & rn_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.weight = nn.Parameter(torch.empty(in_features, in_features, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(in_features, dtype=torch.float32))
        bound = 1.0 / (in_features ** 0.5)
        torch.nn.init.uniform_(self.weight, -bound, bound)
        torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = K  # dense maps K -> K; GLU halves last dim -> K/2
        out = torch.empty((M, N // 2), dtype=x.dtype, device=x.device)

        BM = 64
        BN = 64
        BK = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N // 2, BN))
        _sin_gemm_glu_kernel[grid](x, self.weight, self.bias, out, M, N, K,
                                   BM=BM, BN=BN, BK=BK)
        return out
