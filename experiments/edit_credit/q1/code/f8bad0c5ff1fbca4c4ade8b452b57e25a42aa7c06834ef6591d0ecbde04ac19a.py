import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_hardtanh_linear_kernel(
    Xp,          # *fp32  (M, K)   input activations
    Wp,          # *fp32  (N, K)   nn.Linear weight
    Bp,          # *fp32  (N,)     nn.Linear bias
    Op,          # *fp32  (M, N)   output
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    A_ptrs = Xp + rm[:, None] * K + rk[None, :]
    # W stored (N, K); load (BK, BN) tile for dot(A (BM,BK), W (BK,BN))
    W_ptrs = Wp + rn[None, :] * K + rk[:, None]

    acc = tl.zeros((BM, BN), dtype=Xp.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        a_mask = (rm[:, None] < M) & (rk[None, :] < K)
        w_mask = (rn[None, :] < N) & (rk[:, None] < K)
        a = tl.load(A_ptrs, mask=a_mask, other=0.0)
        a = tl.maximum(a, 0.0)
        a = tl.minimum(a, 1.0)
        w = tl.load(W_ptrs, mask=w_mask, other=0.0)
        acc = tl.dot(a, w, acc)
        A_ptrs += BK
        W_ptrs += BK

    bias = tl.load(Bp + rn, mask=rn < N, other=0.0)
    acc = acc + bias[None, :]

    O_ptrs = Op + rm[:, None] * N + rn[None, :]
    o_mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(O_ptrs, acc, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        W = self.linear.weight
        bias = self.linear.bias
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 64
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_hardtanh_linear_kernel[grid](
            x, W, bias, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
