import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(
    x_ptr, out_ptr,
    C, H, W,
    OH, OW,
    BLOCK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_t = tl.program_id(2)

    # flat index over the OH x OW output tile
    t = pid_t * BLOCK + tl.arange(0, BLOCK)
    oh = t // OW
    ow = t % OW

    t_ok = t < (OH * OW)
    oh_ok = oh < OH
    ow_ok = ow < OW
    inb = t_ok & oh_ok & ow_ok

    # window origin in input coords
    ih0 = 2 * oh
    iw0 = 2 * ow

    base = pid_n * (C * H * W) + pid_c * (H * W)

    o00 = ih0 * W + iw0
    o01 = ih0 * W + (iw0 + 1)
    o10 = (ih0 + 1) * W + iw0
    o11 = (ih0 + 1) * W + (iw0 + 1)

    inb_10 = inb & ((ih0 + 1) < H)
    inb_01 = inb & ((iw0 + 1) < W)
    inb_11 = inb & ((ih0 + 1) < H) & ((iw0 + 1) < W)

    m00 = tl.load(x_ptr + base + o00, mask=inb, other=float("-inf"))
    m01 = tl.load(x_ptr + base + o01, mask=inb_01, other=float("-inf"))
    m10 = tl.load(x_ptr + base + o10, mask=inb_10, other=float("-inf"))
    m11 = tl.load(x_ptr + base + o11, mask=inb_11, other=float("-inf"))

    val = tl.maximum(tl.maximum(m00, m01), tl.maximum(m10, m11))

    obase = pid_n * (C * OH * OW) + pid_c * (OH * OW)
    tl.store(out_ptr + obase + t, val, mask=inb)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        OH = H // 2
        OW = W // 2
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        if OH * OW == 0:
            return out

        BLOCK = 64
        grid = (N, C, triton.cdiv(OH * OW, BLOCK))
        _maxpool2d_kernel[grid](
            x, out, C, H, W, OH, OW,
            BLOCK=BLOCK,
        )
        return out
