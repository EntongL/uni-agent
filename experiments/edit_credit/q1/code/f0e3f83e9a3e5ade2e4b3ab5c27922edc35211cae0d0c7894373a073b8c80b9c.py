import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_zeropad_ln_kernel(
    x_ptr, out_ptr, w_ptr, b_ptr,
    C, H, W, H_out, W_out,
    ph_top, ph_left,
    SPATIAL,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < SPATIAL
    k = offs
    r = k // W_out
    col = k % W_out

    in_h = (r >= ph_top) & (r < ph_top + H)
    in_w = (col >= ph_left) & (col < ph_left + W)
    inb = in_h & in_w & mask

    src_base = ((b * C + c) * H + (r - ph_top)) * W + (col - ph_left)
    x = tl.load(x_ptr + src_base, mask=inb, other=0.0)

    inv_n = 1.0 / tl.cast(SPATIAL, tl.float32)
    mean = tl.sum(x) * inv_n
    xc = x - mean
    var = tl.sum(xc * xc) * inv_n
    rstd = tl.rsqrt(var + eps)

    gamma = tl.load(w_ptr + c)
    beta = tl.load(b_ptr + c)
    y = xc * rstd * gamma + beta

    out_base = ((b * C + c) * H_out + r) * W_out + col
    tl.store(out_ptr + out_base, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = padding
        self.eps = 1e-5
        self.register_buffer("weight", torch.ones(num_channels))
        self.register_buffer("bias", torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        ph_top, ph_left, ph_right, ph_bottom = self.padding
        H_out = H + ph_top + ph_bottom
        W_out = W + ph_left + ph_right
        SPATIAL = H_out * W_out

        out = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)
        grid = (B, C)
        _fused_zeropad_ln_kernel[grid](
            x, out, self.weight, self.bias,
            C, H, W, H_out, W_out,
            ph_top, ph_left,
            SPATIAL, self.eps,
            BLOCK_SIZE=triton.next_power_of_2(SPATIAL),
        )
        return out
