import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_glu_kernel(X, OUT,
                     M, H,  # rows, half-width (last_dim // 2)
                     FULL_H: tl.constexpr,
                     BM: tl.constexpr):
    # Each program handles one row-block of BM rows across the full half-width H.
    # H is small (<= FULL_H) so we load the entire half-row tile at once.
    pid_m = tl.program_id(0)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, FULL_H)

    mask_m = offs_m < M
    mask_n = offs_n < H
    mask2d = mask_m[:, None] & mask_n[None, :]

    row_stride = 2 * H
    lptr = X + offs_m[:, None] * row_stride + offs_n[None, :]
    rptr = X + offs_m[:, None] * row_stride + (offs_n[None, :] + H)

    lx = tl.load(lptr, mask=mask2d, other=0.0)
    rx = tl.load(rptr, mask=mask2d, other=0.0)

    lx = tl.ceil(lx)
    rx = tl.ceil(rx)

    sig = tl.sigmoid(rx)
    out = lx * sig

    optr = OUT + offs_m[:, None] * H + offs_n[None, :]
    tl.store(optr, out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        H = K // 2
        out = torch.empty((M, H), device=x.device, dtype=x.dtype)

        FULL_H = 1
        while FULL_H < H:
            FULL_H *= 2
        BM = 1
        while BM < M:
            BM *= 2
        if BM > 256:
            BM = 256

        grid = (triton.cdiv(M, BM),)
        _ceil_glu_kernel[grid](x, out, M, H, FULL_H=FULL_H, BM=BM)
        return out
