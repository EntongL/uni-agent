import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(
    x_ptr, out_ptr,
    N, C, H, W, H_out, W_out, inv_scale,
    BLOCK: tl.constexpr,
):
    # Each program handles BLOCK output pixels (flattened over N*C*H_out*W_out)
    pid = tl.program_id(0)
    total = N * C * H_out * W_out
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total

    # decompose flat index into (n, c, oy, ox)
    ox = idx % W_out
    tmp = idx // W_out
    oy = tmp % H_out
    tmp = tmp // H_out
    c = tmp % C
    n = tmp // C

    # bilinear interpolation (align_corners=False)
    in_y = (oy + 0.5) * inv_scale - 0.5
    in_x = (ox + 0.5) * inv_scale - 0.5

    y0 = tl.floor(in_y).to(tl.int32)
    x0 = tl.floor(in_x).to(tl.int32)
    y1 = y0 + 1
    x1 = x0 + 1

    fy = in_y - y0
    fx = in_x - x0

    # clamp for safe indexing
    y0c = tl.minimum(tl.maximum(y0, 0), H - 1)
    y1c = tl.minimum(tl.maximum(y1, 0), H - 1)
    x0c = tl.minimum(tl.maximum(x0, 0), W - 1)
    x1c = tl.minimum(tl.maximum(x1, 0), W - 1)

    # input base offset for this (n, c)
    base = x_ptr + (n * C + c) * H * W

    top_left = tl.load(base + y0c * W + x0c, mask=mask, other=0.0)
    top_right = tl.load(base + y0c * W + x1c, mask=mask, other=0.0)
    bot_left = tl.load(base + y1c * W + x0c, mask=mask, other=0.0)
    bot_right = tl.load(base + y1c * W + x1c, mask=mask, other=0.0)

    top = top_left * (1 - fx) + top_right * fx
    bot = bot_left * (1 - fx) + bot_right * fx
    val = top * (1 - fy) + bot * fy

    # GELU tanh approximation
    sqrt_2_over_pi = 0.7978845608028654
    inner = sqrt_2_over_pi * (val + 0.044715 * val * val * val)
    exp_val = tl.exp(-2.0 * inner)
    tanh_val = (1.0 - exp_val) / (1.0 + exp_val)
    gelu_val = 0.5 * val * (1.0 + tanh_val)

    tl.store(out_ptr + idx, gelu_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        scale = self.scale_factor
        H_out = int(H * scale)
        W_out = int(W * scale)
        inv_scale = 1.0 / scale

        out = torch.empty((N, C, H_out, W_out), device=x.device, dtype=x.dtype)

        BLOCK = 256
        total = N * C * H_out * W_out
        grid = ((total + BLOCK - 1) // BLOCK,)

        _bilinear_gelu_kernel[grid](
            x, out, N, C, H, W, H_out, W_out, inv_scale,
            BLOCK=BLOCK,
        )
        return out
