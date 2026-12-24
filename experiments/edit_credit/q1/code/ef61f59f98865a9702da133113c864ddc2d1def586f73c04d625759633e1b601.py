import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nearest_upsample_neg_kernel(
    x_ptr,
    y_ptr,
    # output dims
    B, C, H_out, W_out,
    H_in, W_in,
    sf,
    # strides
    sx_b, sx_c, sx_h, sx_w,
    sy_b, sy_c, sy_h, sy_w,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_cw = tl.program_id(1)

    b = pid_bh // (H_out // BLOCK_H)
    h_blk = pid_bh % (H_out // BLOCK_H)

    c = pid_cw // (W_out // BLOCK_W)
    w_blk = pid_cw % (W_out // BLOCK_W)

    offs_h = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = w_blk * BLOCK_W + tl.arange(0, BLOCK_W)

    # nearest-exact integer scale mapping
    h_in = offs_h // sf
    w_in = offs_w // sf

    x_ptrs = x_ptr + b * sx_b + c * sx_c + h_in[:, None] * sx_h + w_in[None, :] * sx_w
    vals = tl.load(x_ptrs)
    vals = -vals

    y_ptrs = y_ptr + b * sy_b + c * sy_c + offs_h[:, None] * sy_h + offs_w[None, :] * sy_w
    tl.store(y_ptrs, vals)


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

        BLOCK_H = 8
        BLOCK_W = 8
        # tile sizes must divide output dims
        while (H_out % BLOCK_H) != 0 and BLOCK_H > 1:
            BLOCK_H //= 2
        while (W_out % BLOCK_W) != 0 and BLOCK_W > 1:
            BLOCK_W //= 2

        grid = (B * (H_out // BLOCK_H), C * (W_out // BLOCK_W))
        _nearest_upsample_neg_kernel[grid](
            x, y,
            B, C, H_out, W_out,
            H_in, W_in,
            sf,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            y.stride(0), y.stride(1), y.stride(2), y.stride(3),
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return y
