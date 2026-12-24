import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator: x -> Hardtanh(min_val=0, max_val=1) -> Linear(in_features, out_features).
#   y = clamp(x, 0, 1) @ W^T + b,  x [M, K], W row-major [N, K], b [N], y [M, N].
#
# Fused Triton GEMM. Each program computes a (BM, BN) output tile by tiling over K
# with tl.dot: the hardtanh clamp is applied to the loaded x tile, accumulated with
# the transposed weight tile, and the learned bias is added to the accumulator.
@triton.jit
def _hardtanh_linear_kernel(
    Xp, Wp, Bp, Yp,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = Wp + offs_k[:, None] * K + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        a = tl.minimum(tl.maximum(a, 0.0), 1.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    bvec = tl.load(Bp + offs_n).to(tl.float32)
    acc += bvec[None, :]

    y_ptrs = Yp + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc.to(Yp.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.hardtanh = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        w = self.linear.weight
        b = self.linear.bias
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 64
        BN = 64
        BK = 64
        _hardtanh_linear_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, w, b, y, M, N, K, BM=BM, BN=BN, BK=BK)
        return y
