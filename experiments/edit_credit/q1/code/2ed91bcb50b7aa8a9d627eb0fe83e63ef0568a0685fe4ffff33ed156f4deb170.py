import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_upsample_nearest_kernel(
    x_ptr,
    sign_ptr,
    out_ptr,
    B, C, H, W,
    s,
    Hs, Ws,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    n_out = B * C * Hs * Ws
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_out

    # decompose flat output index into (b, c, h, w)
    w = offs % Ws
    tmp = offs // Ws
    h = tmp % Hs
    tmp = tmp // Hs
    c = tmp % C
    b = tmp // C

    # nearest (align_corners=False) source coords, clamped
    sh = (h + 0.5) * (H / Hs) - 0.5
    sw = (w + 0.5) * (W / Ws) - 0.5
    shi = tl.maximum(tl.minimum(tl.floor(sh).to(tl.int32), H - 1), 0)
    swi = tl.maximum(tl.minimum(tl.floor(sw).to(tl.int32), W - 1), 0)

    # load contiguous sign vector, then gather per-element channel value
    cvec = tl.arange(0, BLOCK_C)
    sgn_vec = tl.load(sign_ptr + cvec)
    sgn = tl.gather(sgn_vec, c, 0)

    x = tl.load(x_ptr + ((b * C + c) * H + shi) * W + swi, mask=mask)
    prod = x * sgn
    val = tl.where(prod > 0, 1.0, tl.where(prod < 0, -1.0, 0.0))

    tl.store(out_ptr + offs, val.to(out_ptr.dtype.element_ty), mask=mask)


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
        Hs = H * s
        Ws = W * s
        out = torch.empty((B, C, Hs, Ws), device=x.device, dtype=x.dtype)
        n_out = B * C * Hs * Ws
        BLOCK_SIZE = 1024
        BLOCK_C = triton.next_power_of_2(max(C, 1))
        grid = (triton.cdiv(n_out, BLOCK_SIZE),)
        _sign_upsample_nearest_kernel[grid](
            x, self.sign, out,
            B, C, H, W, s, Hs, Ws,
            BLOCK_SIZE=BLOCK_SIZE,
            BLOCK_C=BLOCK_C,
        )
        return out
