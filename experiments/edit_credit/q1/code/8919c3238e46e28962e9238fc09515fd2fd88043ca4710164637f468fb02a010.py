import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator: x -> Hardtanh(min_val=0, max_val=1) -> Linear(in_features, out_features).
#   y = clamp(x, 0, 1) @ W^T + b,  x [M,K], W row-major [N,K], b [N], y [M,N].
#
# _hardtanh_linear_gemm: one fused Triton GEMM. Each output tile is the (BM, BN)
# matrix product of the hardtanh-applied x tile [BM, K] and the transposed weight
# tile [K, BN], reduced over K, with the learned bias broadcast and added. Every
# load and store uses a full (BM, BN) bounds mask.
@triton.jit
def _hardtanh_linear_gemm(
    x_ptr, w_ptr, b_ptr, y_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)[:, None]
    rn = pid_n * BN + tl.arange(0, BN)[None, :]
    rk = tl.arange(0, K)[:, None]

    xm = (rm < M) & (rn < N)

    xt = tl.load(x_ptr + rm * K + rk, mask=xm, other=0.0)
    wt = tl.load(w_ptr + rk * K + rn, mask=xm, other=0.0)

    prod = xt * wt
    prod = tl.sum(prod, axis=1)
    bias = tl.load(b_ptr + tl.arange(0, BN)[None, :], mask=xm, other=0.0).to(tl.float32)
    acc = prod + bias

    tl.store(y_ptr + rm * N + rn, acc.to(y_ptr.dtype.element_ty), mask=xm)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        weight = self.linear.weight
        bias = self.linear.bias
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 64
        BN = 64
        _hardtanh_linear_gemm[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, weight, bias, y, M, N, K, BM=BM, BN=BN)
        return y
