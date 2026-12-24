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
    TOTAL,
    TILE: tl.constexpr,
):
    # F.pad(x, (PL, PR, PT, PB)) then torch.sign.
    # x is [N, C, H, W] contiguous; y is [N, C, OH, OW] contiguous.
    # Fixed grid of 256 programs; each loops over the flattened (plane, oh)
    # cells via tl.num_programs(0) and writes one output row of OW cols.
    # For output cell (n, c, oh, ow): interior (PT <= oh < PT+H and
    # PL <= ow < PL+W) takes sign(x[n, c, oh-PT, ow-PL]); the border
    # (zero-padded) is sign(0) == 0.
    col = tl.arange(0, TILE)
    dt = x_ptr.dtype.element_ty
    one = tl.full((), 1, dtype=dt)
    neg_one = tl.full((), -1, dtype=dt)
    zero = tl.full((), 0, dtype=dt)

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for it in range(pid, TOTAL, nprog):
        plane = it // OH                 # plane == n*C + c
        oh = it % OH
        in_h = oh - PT
        in_hg = (in_h >= 0) & (in_h < H)
        interior = in_hg

        owc = col
        mask = owc < OW
        in_wc = owc - PL
        wvalid = (in_wc >= 0) & (in_wc < W)
        valid = mask & wvalid

        plane_base = plane * H * W
        xb = x_ptr + plane_base + in_h * W + in_wc
        xval = tl.load(xb, mask=valid, other=zero)

        s = tl.where(xval > zero, one, tl.where(xval < zero, neg_one, zero))
        s = tl.where(valid, s, zero)
        s = tl.where(interior, s, zero)

        ob = y_ptr + plane * OH * OW + oh * OW + owc
        tl.store(ob, s, mask=mask)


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
        NPLANE = N * C
        TOTAL = NPLANE * OH

        _pad_sign_kernel[(256,)](
            x, y,
            C, H, W,
            pt, pb, pl, pr,
            OH, OW,
            NPLANE,
            TOTAL,
            TILE=TILE,
        )
        return y
