import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_upsample_kernel(
    x_ptr, sign_ptr, out_ptr,
    B, C, H, W, s,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    # linear index over B*C*H*W
    HW = H * W
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * HW
    mask = idx < total

    # decompose idx -> b, c, h, w
    w = idx % W
    hw = idx // W
    h = hw % H
    c = (idx // HW) % C
    b = idx // (C * HW)

    # source element x[b, c, h, w]
    src_off = ((b * C + c) * H + h) * W + w
    xv = tl.load(x_ptr + src_off, mask=mask)
    sv = tl.load(sign_ptr + c, mask=mask)
    prod = xv * sv
    sgn = tl.where(prod > 0, 1.0, tl.where(prod < 0, -1.0, 0.0))

    # nearest-neighbor upsample: out[b, c, h*s + i, w*s + j] = sgn
    # out linear index = (((b*C + c)*Hs + hs)*Ws + ws)
    # where hs = h*s + i, ws = w*s + j
    # base for (b,c,h,w) block of s*s outputs:
    #   out_off = ((b*C + c)*Hs + (h*s + i))*Ws + (w*s + j)
    #            = ((b*C + c)*Hs + h*s)*Ws + w*s + i*Ws + j
    #            = base_bc_h + w*s + i*Ws + j
    # base_bc_h = ((b*C + c)*Hs + h*s)*Ws
    Hs = H * s
    Ws = W * s
    base = ((b * C + c) * Hs + h * s) * Ws + w * s

    for i in tl.static_range(s):
        for j in tl.static_range(s):
            out_off = base + i * Ws + j
            tl.store(out_ptr + out_off, sgn, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, upscale_factor: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.upscale_factor = upscale_factor
        self.sign = nn.Parameter(torch.ones(in_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        s = self.upscale_factor
        x = x.contiguous()
        sign = self.sign.contiguous()
        out = torch.empty((B, C, H * s, W * s), dtype=x.dtype, device=x.device)

        total = B * C * H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _sign_upsample_kernel[grid](
            x, sign, out,
            B, C, H, W, s,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
