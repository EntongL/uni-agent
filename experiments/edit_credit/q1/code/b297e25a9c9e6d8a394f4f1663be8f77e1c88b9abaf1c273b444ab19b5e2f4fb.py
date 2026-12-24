import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_avgpool_kernel(
    X_ptr, Out_ptr,
    N, C, H, W, OH, OW,
    POOL_H: tl.constexpr, POOL_W: tl.constexpr,
    BLOCK_OH: tl.constexpr, BLOCK_OW: tl.constexpr,
):
    pid_oh = tl.program_id(0)
    pid_ow = tl.program_id(1)
    pid_nc = tl.program_id(2)
    n = pid_nc // C
    c = pid_nc % C

    oh_base = pid_oh * BLOCK_OH
    ow_base = pid_ow * BLOCK_OW

    # input tile shape: (BLOCK_OH*POOL_H, BLOCK_OW*POOL_W)
    IH: tl.constexpr = BLOCK_OH * POOL_H
    IW: tl.constexpr = BLOCK_OW * POOL_W

    # absolute input row/col offsets for the tile
    in_h = oh_base * POOL_H + tl.arange(0, IH)
    in_w = ow_base * POOL_W + tl.arange(0, IW)

    # load input tile: (IH, IW)
    x_ptrs = X_ptr + n * C * H * W + c * H * W + in_w[None, :] * 1 + in_w[None, :] * 0
    # Actually: X[n, c, h, w] is at offset n*C*H*W + c*H*W + h*W + w
    base_offset = n * C * H * W + c * H * W
    x_ptrs = X_ptr + base_offset + in_h[:, None] * W + in_w[None, :]

    mask_h = in_h < H
    mask_w = in_w < W
    mask2d = mask_h[:, None] & mask_w[None, :]
    x_tile = tl.load(x_ptrs, mask=mask2d, other=0.0)

    # triu mask: element (h, w) kept if w >= h (absolute positions)
    abs_h = oh_base * POOL_H + tl.arange(0, IH)
    abs_w = ow_base * POOL_W + tl.arange(0, IW)
    triu_mask = abs_w[None, :] >= abs_h[:, None]
    x_tile = tl.where(triu_mask, x_tile, 0.0)

    # reshape to (BLOCK_OH, POOL_H, BLOCK_OW, POOL_W) and sum over POOL dims
    # x_tile shape: (BLOCK_OH*POOL_H, BLOCK_OW*POOL_W)
    # reshape: (BLOCK_OH, POOL_H, BLOCK_OW, POOL_W)
    x_4d = tl.reshape(x_tile, (BLOCK_OH, POOL_H, BLOCK_OW, POOL_W))
    # sum over axes 1 and 3
    out_2d = tl.sum(tl.sum(x_4d, axis=1), axis=1)  # (BLOCK_OH, BLOCK_OW)

    # divide by POOL_H * POOL_W
    out_2d = out_2d / (POOL_H * POOL_W)

    # store output tile
    out_h = oh_base + tl.arange(0, BLOCK_OH)
    out_w = ow_base + tl.arange(0, BLOCK_OW)
    out_ptrs = Out_ptr + n * C * OH * OW + c * OH * OW + out_h[:, None] * OW + out_w[None, :]
    out_mask = (out_h < OH)[:, None] & (out_w < OW)[None, :]
    tl.store(out_ptrs, out_2d, mask=out_mask)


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

        BLOCK_OH = 16
        BLOCK_OW = 16

        grid = (triton.cdiv(OH, BLOCK_OH), triton.cdiv(OW, BLOCK_OW), N * C)
        _triu_avgpool_kernel[grid](
            x, out,
            N, C, H, W, OH, OW,
            POOL_H=POOL_H, POOL_W=POOL_W,
            BLOCK_OH=BLOCK_OH, BLOCK_OW=BLOCK_OW,
        )
        return out
