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
    w_ptrs = W + (offs_n[None, :] * K) + offs_k[:, None]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in tl.range(0, tl.cdiv(K, BK)):
        k_start = _ * BK
        k_off = k_start + offs_k
        k_valid = k_off < K
        a = tl.load(x_ptrs, mask=mask_m[:, None] & k_valid[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=k_valid[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK

    bvals = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += bvals[None, :]

    sig = tl.sigmoid(acc.to(tl.float32))
    out = tl.ceil(sig).to(Y.dtype.element_ty)

    y_ptrs = Y + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(y_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        M = x.shape[0]
        K = self._in_features
        N = self._out_features

        weight = self.fc.weight
        bias = self.fc.bias

        x2 = x.contiguous()
        w2 = weight.contiguous()
        b2 = bias.contiguous()

        y = torch.empty((M, N), device=x.device, dtype=x2.dtype)

        # M small (16). Pad M block to next pow2 >= M but cap for dot min dim 16.
        BM_pow = triton.next_power_of_2(M)
        if BM_pow < 16:
            BM_pow = 16
        # keep BM within a sane cap without min(): BM <= 128 always true here for these M
        BM = BM_pow
        BN = 64
        BK = 128 if (K % 128 == 0) else (64 if (K % 64 == 0) else triton.next_power_of_2(K))
        if BK < 16:
            BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_sigmoid_ceil_kernel[grid](
            x2, w2, b2, y,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return y
