import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_cos_kernel(X, OUT,
                     BN, BC, BH, BW,
                     TILE_H: tl.constexpr, TILE_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    h_start = pid_h * TILE_H
    w_start = pid_w * TILE_W

    h_offsets = h_start + tl.arange(0, TILE_H)
    w_offsets = w_start + tl.arange(0, TILE_W)

    # X shape: (BN, BC, BH, BW)
    # For each (b, h, w), compute mean over c, then cos
    acc = tl.zeros((TILE_H, TILE_W), dtype=X.dtype.element_ty)
    for c in tl.range(0, BC):
        ptrs = X + (pid_b * BC + c) * BH * BW + h_offsets[:, None] * BW + w_offsets[None, :]
        mask_h = (h_start + tl.arange(0, TILE_H)) < BH
        mask_w = (w_start + tl.arange(0, TILE_W)) < BW
        mask = mask_h[:, None] & mask_w[None, :]
        vals = tl.load(ptrs, mask=mask, other=0.0)
        acc += vals

    acc = acc / BC
    acc = tl.cos(acc)

    out_ptrs = OUT + pid_b * BH * BW + h_offsets[:, None] * BW + w_offsets[None, :]
    mask_h = (h_start + tl.arange(0, TILE_H)) < BH
    mask_w = (w_start + tl.arange(0, TILE_W)) < BW
    mask_out = mask_h[:, None] & mask_w[None, :]
    tl.store(out_ptrs, acc, mask=mask_out)


class ModelNew(nn.Module):
    def __init__(self, input_channels, kernel_size, stride, padding):
        super().__init__()
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        BN, BC, BH, BW = x.shape
        OUT = torch.empty((BN, 1, BH, BW), dtype=x.dtype, device=x.device)
        TILE_H = 16
        TILE_W = 16
        grid = (BN, triton.cdiv(BH, TILE_H), triton.cdiv(BW, TILE_W))
        _mean_cos_kernel[grid](
            x, OUT,
            BN, BC, BH, BW,
            TILE_H=TILE_H, TILE_W=TILE_W,
        )
        return OUT
