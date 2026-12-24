import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_pad_kernel(
    Xp, Op,
    B, C, H, W,          # input spatial/channel dims
    OH, OW,              # output spatial dims = H+2, W+2
    padding_value,
    BLOCK_W: tl.constexpr,
):
    # each program handles one (b, c, oh) output row of length OW
    pid_bc = tl.program_id(0)
    oh = tl.program_id(1)

    b = pid_bc // C
    c = pid_bc % C

    # output row base pointer: Op[b, c, oh, :]
    row_out = Op + ((b * C + c) * OH + oh) * OW

    w = tl.arange(0, BLOCK_W)
    mask_w = w < OW

    ow = w  # 0..OW-1
    # interior column iff 1 <= ow <= W
    interior_w = (ow >= 1) & (ow <= W)
    # interior row iff 1 <= oh <= H
    interior_h = (oh >= 1) & (oh <= H)
    interior = interior_w & interior_h

    # input coords ow-1, oh-1 ; clamp to valid in-bounds range so pointer never OOB
    wi = ow - 1
    hi0 = oh - 1
    # clamp hi scalar to [0, H-1]
    hi_c = tl.where(hi0 < 0, 0, hi0)
    hi_c = tl.where(hi_c > (H - 1), H - 1, hi_c)
    # clamp wi vector to [0, W-1]
    wi_c = tl.where(wi < 0, 0, wi)
    wi_c = tl.where(wi_c > (W - 1), W - 1, wi_c)

    src = Xp + ((b * C + c) * H + hi_c) * W + wi_c
    xv = tl.load(src, mask=mask_w, other=0.0)
    ev = tl.exp(xv)

    val = tl.where(interior, ev, padding_value)
    tl.store(row_out + w, val, mask=mask_w)


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_value):
        super().__init__()
        self.in_channels = in_channels
        self.padding_value = padding_value

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        OH = H + 2
        OW = W + 2
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_W = triton.next_power_of_2(OW)
        grid = (B * C, OH)
        _exp_pad_kernel[grid](
            x, out,
            B, C, H, W,
            OH, OW,
            self.padding_value,
            BLOCK_W=BLOCK_W,
        )
        return out
