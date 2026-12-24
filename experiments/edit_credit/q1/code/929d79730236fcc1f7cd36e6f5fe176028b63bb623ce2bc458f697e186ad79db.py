import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(
    X, W, B, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BKK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    z = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in tl.range(0, K, BKK):
        offs_k = kk + tl.arange(0, BKK)
        mask_k = offs_k < K
        # xk: (BM, BKK) ; wk: (BN, BKK)
        xk = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                     mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        wk = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                     mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        # reshape to 3D then broadcast to (BM, BN, BKK)
        xa = tl.reshape(xk, (BM, 1, BKK))
        wa = tl.reshape(wk, (1, BN, BKK))
        prod = xa * wa
        z += tl.sum(prod, axis=2)

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    z += bias[None, :]

    # tanh
    z = tl.math.tanh(z)
    # gelu (erf)
    gelu = 0.5 * z * (1.0 + tl.math.erf(z * 0.7071067811865476))

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, gelu.to(OUT.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = w.shape[0]

        x = x.contiguous()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 32
        BKK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_tanh_gelu_kernel[grid](
            x, w, b, out,
            M, N, K,
            BM=BM, BN=BN, BKK=BKK,
        )
        return out
