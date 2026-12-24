import torch
import torch.nn as nn
import triton
import triton.language as tl


# ZeroPad2d(padding_size) then torch.gt(x, threshold).
# padding_size is (pad_left, pad_right, pad_top, pad_bottom) for the spatial (W, H) dims.
# Output dtype is bool. Padded (outside-input) positions hold 0.0 before the comparison.
@triton.jit
def _zeropad_gt_kernel(
    X, OUT,
    B, C, H, W,          # input spatial / batch / channel dims
    padL, padR, padT, padB,
    threshold,
    HW_OUT,              # H_OUT * W_OUT
    BLOCK_SIZE: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_blk = tl.program_id(1)

    b = pid_bc // C
    c = pid_bc % C

    H_OUT = H + padT + padB
    W_OUT = W + padL + padR

    # linear index within (H_OUT, W_OUT) plane for this (b,c)
    offs = pid_blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_hw = offs < HW_OUT

    oh = offs // W_OUT
    ow = offs % W_OUT

    in_h = oh - padT
    in_w = ow - padL
    valid = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)

    # input pointer base for this (b, c)
    x_base = X + (b * C + c) * (H * W)
    # linear input offset; only meaningful where valid
    in_lin = in_h * W + in_w

    # gather from input where valid, else 0.0 (padded fill value)
    xval = tl.load(x_base + in_lin, mask=valid & mask_hw, other=0.0)

    res = (xval > threshold) & valid  # outside-input -> padded 0.0 compared; but see note

    # NOTE: padded value is 0.0; comparison 0.0 > threshold must be honoured generally.
    # Recompute properly: where not valid, value is 0.0, result = (0.0 > threshold).
    thr_bool = (0.0 > threshold)
    res = tl.where(valid, (xval > threshold), thr_bool)

    out_base = OUT + (b * C + c) * HW_OUT
    tl.store(out_base + offs, res, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self, padding_size, threshold):
        super().__init__()
        # padding_size tuple (pad_left, pad_right, pad_top, pad_bottom)
        ps = tuple(int(v) for v in padding_size)
        self.padL = ps[0]
        self.padR = ps[1]
        self.padT = ps[2]
        self.padB = ps[3]
        self.threshold = float(threshold)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        padL, padR, padT, padB = self.padL, self.padR, self.padT, self.padB
        H_OUT = H + padT + padB
        W_OUT = W + padL + padR
        HW_OUT = H_OUT * W_OUT

        out = torch.empty((B, C, H_OUT, W_OUT), device=x.device, dtype=torch.bool)

        BLOCK_SIZE = 128
        grid = (B * C, triton.cdiv(HW_OUT, BLOCK_SIZE))
        _zeropad_gt_kernel[grid](
            x, out,
            B, C, H, W,
            padL, padR, padT, padB,
            self.threshold,
            HW_OUT,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
