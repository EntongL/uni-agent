import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_lnot_kernel(
    src_ptr, dst_ptr,
    H_in, W_in,
    H_out, W_out,
    n_elem,
    align_corners,
    scale,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem

    Hh = H_out
    Wh = W_out
    Hw = H_out * W_out
    Cw = H_out * W_out

    d = offs
    c = d // Cw
    r = d % Cw
    out_y = r // Wh
    out_x = r % Wh

    if align_corners == 1:
        yf = tl.where(H_out > 1, (out_y.to(tl.float32) * (H_in - 1)) / (H_out - 1), 0.0)
        xf = tl.where(W_out > 1, (out_x.to(tl.float32) * (W_in - 1)) / (W_out - 1), 0.0)
    else:
        yf = (out_y.to(tl.float32) + 0.5) * (H_in / scale) - 0.5
        xf = (out_x.to(tl.float32) + 0.5) * (W_in / scale) - 0.5

    y0f = tl.floor(yf)
    xf0 = tl.floor(xf)
    fy = yf - y0f
    fx = xf - xf0

    y0c = tl.minimum(y0f.to(tl.int32), H_in - 1)
    x0c = tl.minimum(xf0.to(tl.int32), W_in - 1)

    base = (c * H_in + y0c) * W_in + x0c
    s00 = tl.load(src_ptr + base, mask=mask, other=0.0)
    s01 = tl.load(src_ptr + base + 1, mask=mask, other=0.0)
    s10 = tl.load(src_ptr + base + W_in, mask=mask, other=0.0)
    s11 = tl.load(src_ptr + base + W_in + 1, mask=mask, other=0.0)

    top = s00 * (1.0 - fx) + s01 * fx
    bot = s10 * (1.0 - fx) + s11 * fx
    val = top * (1.0 - fy) + bot * fy

    lnot = (val == 0.0).to(tl.float32)
    tl.store(dst_ptr + offs, lnot, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        x = x.contiguous()
        N, C, H_in, W_in = x.shape
        if self.scale_factor is None:
            raise ValueError("scale_factor required")
        scale = float(self.scale_factor)
        H_out = int(round(H_in * scale))
        W_out = int(round(W_in * scale))
        out = torch.empty((N, C, H_out, W_out), device=x.device, dtype=torch.float32)
        n_elem = out.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _bilinear_lnot_kernel[grid](
            x, out, H_in, W_in, H_out, W_out, n_elem,
            1 if self.align_corners else 0, scale,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


def get_inputs():
    batch_size = 128
    channels = 3
    height, width = 32, 32
    return [torch.randn(batch_size, channels, height, width)]


def get_init_inputs():
    scale_factor = 2.0
    mode = "bilinear"
    align_corners = False
    return [scale_factor, mode, align_corners]
