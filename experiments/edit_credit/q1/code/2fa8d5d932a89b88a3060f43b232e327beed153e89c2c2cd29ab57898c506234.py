import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_linear_max_softplus(
    Xp, Wp, Bp, Op,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    X_ptr = Xp + offs_m[:, None] * K + offs_k[None, :]
    # W is [N, K]; out = x @ W^T
    W_ptr = Wp + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        x = tl.load(X_ptr, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w = tl.load(W_ptr, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))
        X_ptr += BK
        W_ptr += BK

    b = tl.load(Bp + offs_n, mask=mask_n, other=0.0)
    acc += b[None, :]

    # reference: maximum(acc, 0) then Softplus(x) = log(1 + exp(x))
    acc = tl.maximum(acc, 0.0)
    sp = tl.log(1.0 + tl.exp(acc))

    Op_ptr = Op + offs_m[:, None] * N + offs_n[None, :]
    tl.store(Op_ptr, sp.to(Op.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, 512)
        self.softplus = nn.Softplus()
        self.in_features = in_features
        self.out_features = 512

    def forward(self, x):
        x = x.contiguous()
        w = self.linear1.weight.contiguous()
        b = self.linear1.bias.contiguous()
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM, BN, BK = 64, 64, 64
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _fused_linear_max_softplus[grid](
            x, w, b, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK, GROUP_M=8,
        )
        return out
