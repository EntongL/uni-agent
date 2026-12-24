import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Y,
                     R, C, D,
                     SXR, SXC, SXD,
                     CBLK: tl.constexpr,
                     DBLK: tl.constexpr):
    # 2D grid over (r-tile, c-tile). Each program reduces over the full
    # reduction dimension D for its CBLK channels and writes CBLK log2 values.
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    r0 = pid_r * CBLK
    c0 = pid_c * CBLK

    rr = r0 + tl.arange(0, CBLK)   # [CBLK]
    cc = c0 + tl.arange(0, CBLK)   # [CBLK]
    d = tl.arange(0, DBLK)         # [DBLK]

    # 3D load mask [CBLK(r), CBLK(c), DBLK(d)]
    mask3 = (rr[:, None, None] < R) & (cc[None, :, None] < C) & (d[None, None, :] < D)

    # X offset: [CBLK(r), CBLK(c), DBLK(d)]
    base = (rr[:, None, None] * SXR
            + cc[None, :, None] * SXC
            + d[None, None, :] * SXD)

    acc = tl.full((CBLK, CBLK), float("-inf"), dtype=tl.float32)
    for d0 in range(0, D, DBLK):
        xoff = base + d0 * SXD
        tile = tl.load(X + xoff, mask=mask3, other=float("-inf"))
        m = tl.max(tile, 2)          # reduce over d -> [CBLK(r), CBLK(c)]
        acc = tl.maximum(acc, m)

    res = tl.math.log2(acc)          # [CBLK(r), CBLK(c)]

    # Y has shape [R, C, 1]; store y[r, c, 0] = res at r*SXC + c (SXD=1).
    mask2 = (rr[:, None] < R) & (cc[None, :] < C)
    yoff = rr[:, None] * SXC + cc[None, :]
    tl.store(Y + yoff, res, mask=mask2)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        R, C, D, _ = x.shape
        y = torch.empty((R, C, 1), dtype=x.dtype, device=x.device)
        CBLK = 16
        DBLK = 64
        grid = (triton.cdiv(R, CBLK), triton.cdiv(C, CBLK))
        _max_log2_kernel[grid](x, y, R, C, D,
                               C * D, D, 1,
                               CBLK=CBLK, DBLK=DBLK)
        return y
