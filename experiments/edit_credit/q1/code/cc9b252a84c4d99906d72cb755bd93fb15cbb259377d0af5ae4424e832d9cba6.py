import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Y,
                     R, C, D,
                     SXR, SXC, SXD,
                     CBLK: tl.constexpr,
                     DBLK: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pid2 = tl.program_id(2)

    c0 = pid1 * CBLK
    d0 = pid0 * DBLK

    cmask = (c0 + tl.arange(0, CBLK)) < C
    dmask = (d0 + tl.arange(0, DBLK)) < D

    acc = tl.full((CBLK, DBLK), float("-inf"), dtype=tl.float32)
    for c in range(C):
        xptr = X + (pid2 * SXR) + ((c0 + c) * SXC) + (d0 * SXD)
        tile = tl.load(xptr, mask=(cmask[:, None] & dmask[None, :]),
                       other=float("-inf"))
        acc = tl.maximum(acc, tile)

    res = tl.math.log2(acc)

    yptr = Y + (pid2 * D) + (c0 * D) + d0
    tl.store(yptr, res, mask=(cmask[:, None] & dmask[None, :]))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        R, C, D, _ = x.shape
        y = torch.empty((R, 1, D, 1), dtype=x.dtype, device=x.device)
        CBLK = 16
        DBLK = 128
        grid = (triton.cdiv(D, DBLK), triton.cdiv(C, CBLK), R)
        _max_log2_kernel[grid](x, y, R, C, D,
                               C * D, D, 1,
                               CBLK=CBLK, DBLK=DBLK)
        return y
