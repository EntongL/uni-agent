import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_tiled(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Fused Linear + ReLU.
    x: (M, K), w: (N, K) [nn.Linear weight layout], bias: (N,)
    out[m, n] = max(0, sum_k x[m,k]*w[n,k] + bias[n])
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k0 in tl.range(0, K, BK):
        rk_cur = k0 + rk
        mask_k = rk_cur < K
        x_load_mask = mask_m[:, None] & mask_k[None, :]
        w_load_mask = mask_n[None, :] & mask_k[:, None]

        a = tl.load(x_ptr + rm[:, None] * K + rk_cur[None, :], mask=x_load_mask, other=0.0)
        b = tl.load(w_ptr + rn[None, :] * K + rk_cur[:, None], mask=w_load_mask, other=0.0)
        acc = tl.dot(a, b, acc)

    bv = tl.load(bias_ptr + rn, mask=mask_n, other=0.0)
    acc += bv[None, :]
    acc = tl.maximum(acc, 0.0)

    om = rm[:, None] * N + rn[None, :]
    store_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptr + om, acc, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self._has_bias = bias
        self.linear = nn.Linear(in_features, out_features, bias)

    def forward(self, x):
        xc = x.contiguous()
        M, K = xc.shape
        N = self.out_features
        w = self.linear.weight
        b = self.linear.bias
        res = torch.empty((M, N), device=xc.device, dtype=xc.dtype)

        BM = 16
        BN = 32
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_relu_tiled[grid](xc, w, b, res, M, N, K,
                                 BM=BM, BN=BN, BK=BK)
        return res
