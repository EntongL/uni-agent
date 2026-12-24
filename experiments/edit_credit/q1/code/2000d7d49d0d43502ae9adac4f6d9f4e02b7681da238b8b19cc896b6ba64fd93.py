import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_linear_gelu_relu_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
):
    # X: [M, K] contiguous row-major.  W (nn.Linear weight): [N, K] contiguous.
    # B: [N].  Y: [M, N].
    # Y[m, n] = relu( gelu( sum_k X[m,k]*W[n,k] + B[n] ) )
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mm = offs_m < M
    mn = offs_n < N

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    if K <= BK:
        # Single tile.  Mask the (possibly partial) K extent so padding contributes 0.
        kmask = offs_k < K
        a = tl.load(x_ptrs, mask=(mm[:, None]) & kmask[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=(mn[:, None]) & kmask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))
    else:
        for _k in range(0, K, BK):
            a = tl.load(x_ptrs, mask=mm[:, None], other=0.0)
            b = tl.load(w_ptrs, mask=mn[:, None], other=0.0)
            acc += tl.dot(a, tl.trans(b))
            x_ptrs += BK
            w_ptrs += BK

    bias = tl.load(B_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    # GELU (torch default / exact erf form): 0.5 * x * (1 + erf(x * sqrt(0.5)))
    xf = acc.to(tl.float32)
    s = xf * 0.70710678118654752019  # x * sqrt(0.5)
    gelu = 0.5 * xf * (1.0 + tl.math.erf(s))
    y = tl.maximum(gelu, 0.0)

    y_ptrs = Y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, y.to(Y_ptr.dtype.element_ty), mask=(mm[:, None]) & (mn[None, :]))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # nn.Linear owns the weight/bias parameters (forward-captured); the fused
        # Triton kernel performs the operator computation on those captured tensors.
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        W = self.linear.weight
        B = self.linear.bias
        M, K = x.shape
        N = W.shape[0]

        Y = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = min(triton.next_power_of_2(max(1, M)), 64)
        BN = min(triton.next_power_of_2(max(1, N)), 64)
        BK = triton.next_power_of_2(max(1, K))

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_gelu_relu_kernel[grid](
            x, W, B, Y,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            EVEN_M=(M % BM == 0),
            EVEN_N=(N % BN == 0),
        )
        return Y
