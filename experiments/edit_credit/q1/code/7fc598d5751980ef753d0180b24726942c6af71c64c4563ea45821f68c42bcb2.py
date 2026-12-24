import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, Y,
                      H, W,
                      BM: tl.constexpr,
                      BK: tl.constexpr):
    pid_m = tl.program_id(0)
    rm = pid_m * BM + tl.arange(0, BM)

    acc = tl.zeros((BM, 1), dtype=X.dtype.element_ty)
    for k0 in range(0, W, BK):
        rk = k0 + tl.arange(0, BK)
        x = tl.load(X + rm[:, None] * W + rk[None, :])
        sig = tl.sigmoid(x)
        mish = x * sig
        acc = acc * mish
    acc = tl.prod(acc, axis=1)
    tl.store(Y + rm, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        M = B * C

        out = torch.empty((B, C, H), device=x.device, dtype=x.dtype)
        outv = out.view(M, H)

        BM = min(32, M)
        BK = min(32, W)
        grid = (triton.cdiv(M, BM),)
        _mish_prod_kernel[grid](x, outv, H, W, BM=BM, BK=BK)
        return out
