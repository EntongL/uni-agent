import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, Y,
                      H, W,
                      BM: tl.constexpr):
    pid_m = tl.program_id(0)
    rm = pid_m * BM + tl.arange(0, BM)

    acc = tl.zeros((BM,), dtype=X.dtype.element_ty)
    for k in range(0, H):
        x = tl.load(X + rm * (H * W) + k * W)
        sig = tl.sigmoid(x)
        acc = acc * (x * sig)

    tl.store(Y + rm, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        M = B * C

        out = torch.empty((B, C, W), device=x.device, dtype=x.dtype)
        outv = out.view(M, W)

        BM = min(64, M)
        grid = (triton.cdiv(M, BM),)
        _mish_prod_kernel[grid](x, outv, H, W, BM=BM)
        return out
