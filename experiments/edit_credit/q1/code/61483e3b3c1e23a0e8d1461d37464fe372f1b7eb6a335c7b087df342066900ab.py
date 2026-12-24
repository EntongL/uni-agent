import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(
    x_ptr, out_ptr,
    C, H, W,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    # output spatial dims (kernel_size=2, stride=2)
    OH = H // 2
    OW = W // 2

    oh = pid_oh * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = pid_ow * BLOCK_W + tl.arange(0, BLOCK_W)

    # base offset for this N,C at the 2x2 window origin
    base = pid_n * (C * H * W) + pid_c * (H * W)

    oh_ok = oh < OH
    ow_ok = ow < OW
    mask2d = oh_ok[:, None] & ow_ok[None, :]

    # window origin in input coords
    ih0 = 2 * oh
    iw0 = 2 * ow

    # offsets for the 4 taps (each [BLOCK_H, BLOCK_W])
    o00 = ih0[:, None] * W + iw0[None, :]
    o01 = ih0[:, None] * W + (iw0 + 1)[None, :]
    o10 = (ih0 + 1)[:, None] * W + iw0[None, :]
    o11 = (ih0 + 1)[:, None] * W + (iw0 + 1)[None, :]

    inb = (oh < OH)[:, None] & (ow < OW)[None, :]
    # second-row / second-col taps must also stay in bounds
    inb_10 = ((ih0 + 1) < H)[:, None] & (ow < OW)[None, :]
    inb_01 = (oh < OH)[:, None] & ((iw0 + 1) < W)[None, :]
    inb_11 = ((ih0 + 1) < H)[:, None] & ((iw0 + 1) < W)[None, :]

    m00 = tl.load(x_ptr + base + o00, mask=inb, other=float("-inf"))
    m01 = tl.load(x_ptr + base + o01, mask=inb_01, other=float("-inf"))
    m10 = tl.load(x_ptr + base + o10, mask=inb_10, other=float("-inf"))
    m11 = tl.load(x_ptr + base + o11, mask=inb_11, other=float("-inf"))

    val = tl.maximum(tl.maximum(m00, m01), tl.maximum(m10, m11))

    # write to output [N, C, OH, OW]
    obase = pid_n * (C * OH * OW) + pid_c * (OH * OW)
    oo = oh[:, None] * OW + ow[None, :]
    tl.store(out_ptr + obase + oo, val, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        OH = H // 2
        OW = W // 2
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        BLOCK_W = 8
        grid = (N, C, triton.cdiv(OH, BLOCK_H), triton.cdiv(OW, BLOCK_W))
        _maxpool2d_kernel[grid](
            x, out, C, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
