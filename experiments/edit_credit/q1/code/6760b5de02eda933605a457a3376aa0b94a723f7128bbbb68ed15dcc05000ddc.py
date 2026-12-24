import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_argmax_kernel(
    x_ptr, out_ptr,
    B, C, H, W, HW,
    upper,
    CB: tl.constexpr,
    WB: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (b, h) row across all W width positions
    b = pid // H
    h = pid - b * H

    c_idx = tl.arange(0, CB)
    w_idx = tl.arange(0, WB)

    # x layout (B, C, H, W) contiguous
    # offset for x[b, c, h, w] = ((b*C + c)*H + h)*W + w = (b*C+c)*HW + h*W + w
    base_b = (b * C) * HW + h * W
    offs = (base_b + c_idx[:, None] * HW) + w_idx[None, :]
    mask = (c_idx[:, None] < C) & (w_idx[None, :] < W)

    vals = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    # ReLU6: clamp to [0, upper]
    vals = tl.minimum(tl.maximum(vals, 0.0), upper)

    # argmax over channel axis (axis 0), first-occurrence on ties
    maxval = tl.max(vals, 0)  # (WB,)
    is_max = (vals == maxval[None, :]) & (c_idx[:, None] < C)
    big = tl.where(is_max, c_idx[:, None].to(tl.float32), float('inf'))
    smallest_c = tl.min(big, 0)  # (WB,) smallest c that is max

    out_offs = ((b * H + h) * W) + w_idx
    out_mask = w_idx < W
    tl.store(out_ptr + out_offs, smallest_c.to(tl.int64), mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, relu6_threshold):
        super().__init__()
        self.num_channels = num_channels
        self.relu6_threshold = float(relu6_threshold)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, H, W), device=x.device, dtype=torch.int64)

        CB = triton.next_power_of_2(C)
        WB = triton.next_power_of_2(W)

        grid = (B * H,)
        _relu6_argmax_kernel[grid](
            x, out,
            B, C, H, W, HW,
            self.relu6_threshold,
            CB=CB, WB=WB,
        )
        return out
