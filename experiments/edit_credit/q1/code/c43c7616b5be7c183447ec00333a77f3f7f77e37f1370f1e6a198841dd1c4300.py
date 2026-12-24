import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad2d_gt_kernel(
    X, OUT,
    B, C, H, W,
    H_OUT, W_OUT,
    pad_top, pad_bottom, pad_left, pad_right,
    threshold,
    zero_gt,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * H_OUT * W_OUT
    valid = offs < total

    # decode linear output index -> (b, c, h_out, w_out)
    w_out = offs % W_OUT
    t1 = offs // W_OUT
    h_out = t1 % H_OUT
    t2 = t1 // H_OUT
    c = t2 % C
    b = t2 // C

    h_in = h_out - pad_top
    w_in = w_out - pad_left

    inb = (h_in >= 0) & (h_in < H) & (w_in >= 0) & (w_in < W) & valid

    # safe clamped input coords for pointer arithmetic
    h_in_s = tl.where(h_in >= 0, h_in, 0)
    w_in_s = tl.where(w_in >= 0, w_in, 0)
    h_in_s = tl.where(h_in_s < H, h_in_s, 0)
    w_in_s = tl.where(w_in_s < W, w_in_s, 0)

    x_lin = ((b * C + c) * H + h_in_s) * W + w_in_s
    xv = tl.load(X + x_lin, mask=inb, other=0.0)

    gt_val = xv > threshold
    res = tl.where(inb, gt_val, zero_gt)
    tl.store(OUT + offs, res, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, padding_size, threshold):
        super().__init__()
        self.pad_left = int(padding_size[0])
        self.pad_right = int(padding_size[1])
        self.pad_top = int(padding_size[2])
        self.pad_bottom = int(padding_size[3])
        self.threshold = threshold

    def forward(self, x):
        B, C, H, W = x.shape
        pt = self.pad_top
        pb = self.pad_bottom
        pl = self.pad_left
        pr = self.pad_right
        H_OUT = H + pt + pb
        W_OUT = W + pl + pr
        out = torch.empty((B, C, H_OUT, W_OUT), dtype=torch.bool, device=x.device)

        total = B * C * H_OUT * W_OUT
        BLOCK_SIZE = 512
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        zero_gt = (0.0 > self.threshold)

        _zeropad2d_gt_kernel[grid](
            x, out,
            B, C, H, W,
            H_OUT, W_OUT,
            pt, pb, pl, pr,
            self.threshold,
            zero_gt,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
