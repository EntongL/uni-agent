import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_isnan_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    H2, W2,
    W2T,  # number of width tiles
    sx_b, sx_c, sx_h, sx_w,
    so_b, so_c, so_h, so_w,
    replace_value,
    BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_cw = tl.program_id(1)
    pid_h = tl.program_id(2)

    pid_c = pid_cw // W2T
    pid_w = pid_cw % W2T

    oh = pid_h * BLOCK + tl.arange(0, BLOCK)
    ow = pid_w * BLOCK + tl.arange(0, BLOCK)

    in_h = oh - 1
    in_w = ow - 1

    valid_h = (oh < H2) & (in_h >= 0) & (in_h < H)
    valid_w = (ow < W2) & (in_w >= 0) & (in_w < W)
    valid2d = valid_h[:, None] & valid_w[None, :]

    x_base = x_ptr + pid_b * sx_b + pid_c * sx_c
    x_off = in_h[:, None] * sx_h + in_w[None, :] * sx_w
    x_val = tl.load(x_base + x_off, mask=valid2d, other=0.0)

    isnan = x_val != x_val
    res = tl.where(isnan, 1.0, 0.0) * replace_value

    out_base = out_ptr + pid_b * so_b + pid_c * so_c
    out_off = oh[:, None] * so_h + ow[None, :] * so_w
    tl.store(out_base + out_off, res, mask=(oh < H2)[:, None] & (ow < W2)[None, :])


class ModelNew(nn.Module):
    def __init__(self, pad_value, replace_value):
        super().__init__()
        self.pad_value = pad_value
        self.replace_value = replace_value

    def forward(self, x):
        B, C, H, W = x.shape
        l, r, t, b = self.pad_value
        H2 = H + t + b
        W2 = W + l + r
        out = torch.empty((B, C, H2, W2), dtype=torch.float32, device=x.device)

        BLOCK = 16
        H2T = triton.cdiv(H2, BLOCK)
        W2T = triton.cdiv(W2, BLOCK)
        grid = (B, C * W2T, H2T)
        _pad_isnan_kernel[grid](
            x,
            out,
            B, C, H, W,
            H2, W2,
            W2T,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            float(self.replace_value),
            BLOCK=BLOCK,
        )
        return out
