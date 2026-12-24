import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, Y,
                      M, N, P,
                      BM: tl.constexpr,
                      BN: tl.constexpr,
                      BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k0 in range(0, P, BK):
        offs = (rm[:, None, None] * N + rn[None, :, None]) * P + (k0 + rk)[None, None, :]
        x = tl.load(X + offs)
        sig = tl.sigmoid(x)
        mish = x * sig
        acc = acc * mish
    yptr = Y + rm[:, None] * N + rn[None, :]
    tl.store(yptr, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        M = B * C
        N = W
        P = H

        out = torch.empty((B, C, W), device=x.device, dtype=x.dtype)
        outv = out.view(M, N)

        BM = min(64, M)
        BN = min(32, N)
        BK = min(16, P)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mish_prod_kernel[grid](x, outv, M, N, P, BM=BM, BN=BN, BK=BK)
        return out
