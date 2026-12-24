import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _padflip_kernel(
    X, OUT,
    H, W, C,
    OB, OC, OH, OW,
    PV,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    ij = tl.program_id(0)
    hpid = tl.program_id(1)
    wpid = tl.program_id(2)

    i = ij // C
    j = ij % C

    offs_h = hpid * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = wpid * BLOCK_W + tl.arange(0, BLOCK_W)

    in_h = (offs_h >= 2) & (offs_h < 2 + H)
    in_w = (offs_w >= 2) & (offs_w < 2 + W)
    in_mw = in_h[:, None] & in_w[None, :]

    sh = offs_h - 2
    sw = offs_w - 2
    sb = OB - 1 - i

    xbase = X + ((sb * C + j) * H + sh[:, None]) * W + sw[None, :]
    xval = tl.load(xbase, mask=in_mw, other=PV)

    is_boundary = ~in_mw
    val = tl.where(is_boundary, PV, xval)

    obase = OUT + ((i * OC + j) * OH + offs_h[:, None]) * OW + offs_w[None, :]
    tl.store(obase, val, mask=(offs_h[:, None] < OH) & (offs_w[None, :] < OW))


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = float(padding_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        OB, OC, OH, OW = B, C, H + 4, W + 4
        out = torch.empty((OB, OC, OH, OW), dtype=x.dtype, device=x.device)

        PV = self.padding_value
        BLOCK_H = 32
        BLOCK_W = 32
        h_tiles = triton.cdiv(OH, BLOCK_H)
        w_tiles = triton.cdiv(OW, BLOCK_W)
        grid = (OB * OC, h_tiles, w_tiles)
        _padflip_kernel[grid](
            x, out,
            H, W, C,
            OB, OC, OH, OW,
            PV,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
