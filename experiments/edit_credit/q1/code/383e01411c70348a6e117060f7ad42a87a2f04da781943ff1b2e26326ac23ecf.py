import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_upsample_kernel(X, S, OUT,
                          B, C, H, W,
                          scale,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    n_out = H * scale
    n_in = W * scale
    total = B * C * n_out * n_in

    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # decompose flat output index
    w = offs % n_in
    tmp = offs // n_in
    h = tmp % n_out
    tmp = tmp // n_out
    c = tmp % C
    b = tmp // C

    # nearest-neighbor source index
    h_in = h // scale
    w_in = w // scale

    src = ((b * C + c) * H + h_in) * W + w_in
    x = tl.load(X + src, mask=mask, other=0.0)
    s = tl.load(S + c, mask=mask, other=1.0)
    y = x * s
    y = tl.where(y > 0, 1.0, tl.where(y < 0, -1.0, 0.0))
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, upscale_factor: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.upscale_factor = upscale_factor
        self.sign = nn.Parameter(torch.ones(in_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        scale = self.upscale_factor
        out = torch.empty((B, C, H * scale, W * scale), device=x.device, dtype=x.dtype)
        total = B * C * H * scale * W * scale
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _sign_upsample_kernel[grid](
            x, self.sign, out,
            B, C, H, W, scale,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
