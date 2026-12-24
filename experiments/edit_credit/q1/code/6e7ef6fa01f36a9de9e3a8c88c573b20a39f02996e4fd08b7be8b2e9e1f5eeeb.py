import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, y_ptr,
    C, H, W,
    PT, PB, PL, PR,
    OH, OW,
    NPLANE,
    TILE: tl.constexpr,
):
    # F.pad(x, (PL, PR, PT, PB)) then torch.sign.
    # x is [N, C, H, W] contiguous; y is [N, C, OH, OW] contiguous.
    # For output cell (n, c, oh, ow): interior (PT <= oh < PT+H and
    # PL <= ow < PL+W) takes sign(x[n, c, oh-PT, ow-PL]); the border
    # (zero-padded) is sign(0) == 0.
    pid = tl.program_id(0)
    pid += tl.program_id(1) * tl.num_programs(0)
    plane = pid // NPLANE          # plane == n*C + c
    r = pid % NPLANE
    oh = r // OW
    ow = r % OW

    in_h = oh - PT
    in_w = ow - PL
    in_hg = (in_h >= 0) & (in_h < H)
    in_wg = (in_w >= 0) & (in_w < W)
    interior = in_hg & in_wg

    # tile of OW columns in the output width dimension
    col = tl.arange(0, TILE)
    owc = ow + col
    mask = owc < OW

    in_wc = owc - PL
    wvalid = (in_wc >= 0) & (in_wc < W)
    valid = mask & wvalid

    plane_base = plane * H * W
    xb = x_ptr + plane_base + in_h * W + in_wc
    xval = tl.load(xb, mask=valid, other=0.0)
    sv = tl.where(valid, tl.sign(xval), 0.0)
    sv = tl.where(interior, sv, 0.0)

    ob = y_ptr + plane * OH * OW + oh * OW + owc
    tl.store(ob, sv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        pt, pb, pl, pr = self.value
        OH = H + pt + pb
        OW = W + pl + pr

        y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        TILE = triton.next_power_of_2(OW)
        NPLANE = OH * OW
        grid_1d = triton.cdiv(N * C * NPLANE, 256)
        g0 = 256
        g1 = triton.cdiv(grid_1d, g0)

        _pad_sign_kernel[(g0, g1)](
            x, y,
            C, H, W,
            pt, pb, pl, pr,
            OH, OW,
            NPLANE,
            TILE=TILE,
        )
        return y
