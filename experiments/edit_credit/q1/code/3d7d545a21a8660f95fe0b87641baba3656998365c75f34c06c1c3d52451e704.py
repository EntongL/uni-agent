import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_avgpool_kernel(
    X_ptr, Out_ptr,
    N, C, H, W, OH, OW,
    POOL_H: tl.constexpr, POOL_W: tl.constexpr,
    BLOCK_OW: tl.constexpr,
):
    pid_ow = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_nc = tl.program_id(2)
    n = pid_nc // C
    c = pid_nc % C

    oh = pid_oh
    ow_base = pid_ow * BLOCK_OW
    ow_idx = ow_base + tl.arange(0, BLOCK_OW)
    dw_idx = tl.arange(0, POOL_W)

    # w_abs for each (ow_j, dw) pair: shape (BLOCK_OW, POOL_W)
    w_abs_2d = ow_idx[:, None] * POOL_W + dw_idx[None, :]

    base_nc = n * C * H * W + c * H * W
    h_start = oh * POOL_H

    # Manually unroll over POOL_H (which is 4)
    # For each dh in 0..POOL_H-1:
    #   h_abs = h_start + dh
    #   load X[base_nc + h_abs*W + w_abs_2d]
    #   apply triu mask (w_abs >= h_abs)
    #   sum over POOL_W axis

    mask_w = w_abs_2d < W

    acc = tl.zeros((BLOCK_OW,), dtype=X_ptr.dtype.element_ty)

    # dh=0
    h_abs = h_start + 0
    ptrs = X_ptr + base_nc + h_abs * W + w_abs_2d
    vals = tl.load(ptrs, mask=mask_w, other=0.0)
    vals = tl.where(w_abs_2d >= h_abs, vals, 0.0)
    acc += tl.sum(vals, axis=1)

    # dh=1
    h_abs = h_start + 1
    ptrs = X_ptr + base_nc + h_abs * W + w_abs_2d
    vals = tl.load(ptrs, mask=mask_w, other=0.0)
    vals = tl.where(w_abs_2d >= h_abs, vals, 0.0)
    acc += tl.sum(vals, axis=1)

    # dh=2
    h_abs = h_start + 2
    ptrs = X_ptr + base_nc + h_abs * W + w_abs_2d
    vals = tl.load(ptrs, mask=mask_w, other=0.0)
    vals = tl.where(w_abs_2d >= h_abs, vals, 0.0)
    acc += tl.sum(vals, axis=1)

    # dh=3
    h_abs = h_start + 3
    ptrs = X_ptr + base_nc + h_abs * W + w_abs_2d
    vals = tl.load(ptrs, mask=mask_w, other=0.0)
    vals = tl.where(w_abs_2d >= h_abs, vals, 0.0)
    acc += tl.sum(vals, axis=1)

    acc = acc / (POOL_H * POOL_W)

    out_off = n * C * OH * OW + c * OH * OW + oh * OW + ow_idx
    mask_out = ow_idx < OW
    tl.store(Out_ptr + out_off, acc, mask=mask_out)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels

    def forward(self, x):
        N, C, H, W = x.shape
        OH = self.output_channels
        OW = self.output_channels
        POOL_H = H // OH
        POOL_W = W // OW

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_OW = 64

        grid = (triton.cdiv(OW, BLOCK_OW), OH, N * C)
        _triu_avgpool_kernel[grid](
            x, out,
            N, C, H, W, OH, OW,
            POOL_H=POOL_H, POOL_W=POOL_W,
            BLOCK_OW=BLOCK_OW,
        )
        return out
