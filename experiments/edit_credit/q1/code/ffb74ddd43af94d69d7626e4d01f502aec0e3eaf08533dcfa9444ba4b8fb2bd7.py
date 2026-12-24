import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_sigmoid_ceil_kernel(
    X, W, B, Y,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + (offs_m[:, None] * K) + offs_k[None, :]
    # W is (N, K), nn.Linear weight; y = x @ W^T + b
    w_ptrs = W + (offs_n[None, :] * K) + offs_k[:, None]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        k_rem = K - _
        k_mask = offs_k[None, :] < k_rem if k_rem < BK else (offs_k[None, :] >= 0)
        a = tl.load(x_ptrs, mask=mask_m[:, None] & (offs_k[None, :] < k_rem), other=0.0)
        b = tl.load(w_ptrs, mask=(offs_k[:, None] < k_rem) & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK

    # load bias
    bvals = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += bvals[None, :]

    # sigmoid
    sig = tl.sigmoid(acc)
    # ceil
    out = tl.ceil(sig)

    y_ptrs = Y + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(y_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        x_orig = x
        M = x.shape[0]
        K = self._in_features
        N = self._out_features

        weight = self.fc.weight  # (N, K)
        bias = self.fc.bias      # (N,)

        x2 = x.contiguous()
        w2 = weight.contiguous()
        b2 = bias.contiguous()

        y = torch.empty((M, N), device=x.device, dtype=x2.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = 64
        BK = min(64, triton.next_power_of_2(K))
        # ensure BK divides handled by mask loop; use power of two
        BK = 64 if K >= 64 else triton.next_power_of_2(K)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_sigmoid_ceil_kernel[grid](
            x2, w2, b2, y,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return y
