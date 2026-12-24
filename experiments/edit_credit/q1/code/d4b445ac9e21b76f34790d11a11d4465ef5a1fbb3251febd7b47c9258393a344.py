import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_linear_kernel(X, W, B, OUT, M, N,
                                 K: tl.constexpr,
                                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mmask = rm < M

    # ---- fused softmax(x, dim=1) then clamp(min=0.0) ----
    kfull = tl.arange(0, K)
    xrow = tl.load(X + rm[:, None] * K + kfull[None, :],
                   mask=mmask[:, None], other=float('-inf'))
    mrow = tl.max(xrow, axis=1)
    e = tl.exp(xrow - mrow[:, None])
    s = e / tl.sum(e, axis=1)[:, None]
    s = tl.maximum(s, 0.0)

    # ---- Linear: acc[m, n] = sum_k s[m, k] * W[n, k] + B[n] ----
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kb = k0 + rk
        kmask = kb < K
        s_tile = tl.load(X + rm[:, None] * K + kb[None, :],
                         mask=mmask[:, None] & kmask[None, :], other=0.0)
        w_tile = tl.load(W + rn[None, :] * K + kb[:, None], mask=kmask[:, None], other=0.0)
        acc += tl.sum(s_tile[:, :, None] * w_tile[None, :, :], axis=1)
    b = tl.load(B + rn)
    acc += b[None, :]

    omask = mmask[:, None] & (rn[None, :] < N)
    tl.store(OUT + rm[:, None] * N + rn[None, :], acc, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.K = 1024
        self.W = nn.Parameter(torch.empty(num_classes, self.K))
        self.b = nn.Parameter(torch.empty(num_classes))
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.W, a=5 ** 0.5)
            bound = 1 / self.K ** 0.5
            nn.init.uniform_(self.b, -bound, bound)

    def forward(self, x):
        M, K = x.shape
        N = self.num_classes
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 16
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _softmax_clamp_linear_kernel[grid](
            x, self.W, self.b, out, M, N, K=K, BM=BM, BN=BN, BK=BK)
        return out
