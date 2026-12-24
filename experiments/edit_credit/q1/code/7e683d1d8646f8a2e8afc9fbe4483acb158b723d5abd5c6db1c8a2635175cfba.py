import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nearest_upsample_neg_kernel(
    x_ptr,
    y_ptr,
    B, C,
    H_in, W_in,
    H_out, W_out,
    sf,
    sx_b, sx_c, sx_h, sx_w,
    sy_b, sy_c, sy_h, sy_w,
    NW,            # W_out // BW
    NBCH,          # B * C * (H_out // BH)
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    pid = tl.program_id(0)
    cw = pid % NW
    bch = pid // NW
    bh = bch % (H_out // BH)
    bc = bch // (H_out // BH)
    c = bc % C
    b = bc // C

    offs_h = bh * BH + tl.arange(0, BH)
    offs_w = cw * BW + tl.arange(0, BW)

    h_in = offs_h // sf
    w_in = offs_w // sf

    xb = x_ptr + b * sx_b + c * sx_c
    yb = y_ptr + b * sy_b + c * sy_c

    vals = tl.load(xb + h_in[:, None] * sx_h + w_in[None, :] * sx_w)
    tl.store(yb + offs_h[:, None] * sy_h + offs_w[None, :] * sy_w, -vals)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H_in, W_in = x.shape
        sf = self.scale_factor
        H_out = H_in * sf
        W_out = W_in * sf

        y = torch.empty((B, C, H_out, W_out), dtype=x.dtype, device=x.device)

        BH = 8
        BW = 16

        grid = (B * C * (H_out // BH) * (W_out // BW),)

        _nearest_upsample_neg_kernel[grid](
            x, y,
            B, C,
            H_in, W_in,
            H_out, W_out,
            sf,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            y.stride(0), y.stride(1), y.stride(2), y.stride(3),
            W_out // BW,
            B * C * (H_out // BH),
            BH=BH,
            BW=BW,
        )
        return y
