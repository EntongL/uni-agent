import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_linear_add_silu(
    X, W, BL, BE, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    x_base = X + rm[:, None] * K + rk[None, :]
    w_base = W + rn[:, None] * K + rk[None, :]

    m_mask = rm < M
    n_mask = rn < N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k0 in range(0, K, BK):
        kk = k0 + rk
        k_mask = kk < K
        x_tile = tl.load(x_base + k0, mask=(m_mask[:, None] & k_mask[None, :]), other=0.0)
        w_tile = tl.load(w_base + k0, mask=(n_mask[:, None] & k_mask[None, :]), other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    bl = tl.load(BL + rn, mask=n_mask, other=0.0)
    be = tl.load(BE + rn, mask=n_mask, other=0.0)
    acc += (bl + be)[None, :]

    out = acc * tl.sigmoid(acc)
    out_ptrs = OUT + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, out, mask=(m_mask[:, None] & n_mask[None, :]))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        W = self.linear.weight
        BL = self.linear.bias
        BE = self.bias

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)
        # tl.dot requires inner dims >= 16; ensure BK at least 16
        if BK < 16:
            BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_add_silu[grid](
            x, W, BL, BE, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
