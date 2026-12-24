import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _apply_triu_kernel(
    X_ptr, Y_ptr,
    H, W,
    numel_per_plane,
    total_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Apply triu mask to each (B*C) plane of shape (H, W)."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements

    # For each element, determine its (plane, h, w) coordinates
    # Layout: [plane * H * W + h * W + w]
    w_idx = offs % W
    hw_idx = offs // W  # h * W + w within plane... no
    # Actually: flat_idx = plane * (H*W) + h * W + w
    # w = flat_idx % W
    # h = (flat_idx // W) % H
    # plane = flat_idx // (H*W)

    w_idx = offs % W
    h_idx = (offs // W) % H

    vals = tl.load(X_ptr + offs, mask=mask, other=0.0)
    # triu: keep if w >= h
    triu_mask = (w_idx >= h_idx) & mask
    result = tl.where(triu_mask, vals, 0.0)
    tl.store(Y_ptr + offs, result, mask=mask)


@triton.jit
def _avg_pool2d_kernel(
    Y_ptr, OUT_ptr,
    in_channels, in_H, in_W, out_H, out_W,
    pool_H, pool_W,
    BLOCK_OH: tl.constexpr,
    BLOCK_OW: tl.constexpr,
):
    """Standard adaptive avg pool2d (exact division case)."""
    pid_bc = tl.program_id(0)
    pid_oh_t = tl.program_id(1)
    pid_ow_t = tl.program_id(2)

    pid_b = pid_bc // in_channels
    pid_c = pid_bc % in_channels

    oh_start = pid_oh_t * BLOCK_OH
    ow_start = pid_ow_t * BLOCK_OW

    oh_i = tl.arange(0, BLOCK_OH)
    ow_i = tl.arange(0, BLOCK_OW)
    oh_abs = oh_start + oh_i
    ow_abs = ow_start + ow_i

    mask_oh = oh_abs < out_H
    mask_ow = ow_abs < out_W
    valid_2d = mask_oh[:, None] & mask_ow[None, :]

    bc_stride = in_channels * in_H * in_W
    c_stride = in_H * in_W
    base = Y_ptr + pid_b * bc_stride + pid_c * c_stride

    acc = tl.zeros((BLOCK_OH, BLOCK_OW), dtype=Y_ptr.dtype.element_ty)

    for dh in tl.range(0, pool_H):
        for dw in tl.range(0, pool_W):
            in_rows = oh_abs * pool_H + dh
            in_cols = ow_abs * pool_W + dw
            offsets_2d = in_rows[:, None] * in_W + in_cols[None, :]
            vals = tl.load(base + offsets_2d, mask=valid_2d, other=0.0)
            acc += vals

    n_elems = pool_H * pool_W
    result = acc / n_elems

    out_bc_stride = in_channels * out_H * out_W
    out_c_stride = out_H * out_W
    out_base = OUT_ptr + pid_b * out_bc_stride + pid_c * out_c_stride
    out_offsets = oh_abs[:, None] * out_W + ow_abs[None, :]
    tl.store(out_base + out_offsets, result, mask=valid_2d)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels

    def forward(self, x):
        batch_size, in_channels, in_H, in_W = x.shape
        out_H = self.output_channels
        out_W = self.output_channels

        pool_H = in_H // out_H
        pool_W = in_W // out_W

        total_bc = batch_size * in_channels
        total_elements = batch_size * in_channels * in_H * in_W

        # Kernel 1: Apply triu
        BLOCK_SIZE = 1024
        num_triu_blocks = triton.cdiv(total_elements, BLOCK_SIZE)
        y = torch.empty_like(x)
        _apply_triu_kernel[(num_triu_blocks,)](
            x, y,
            in_H, in_W,
            in_H * in_W,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        # Kernel 2: Avg pool
        BLOCK_OH = 8
        BLOCK_OW = 8
        num_oh_tiles = triton.cdiv(out_H, BLOCK_OH)
        num_ow_tiles = triton.cdiv(out_W, BLOCK_OW)

        out = torch.empty((batch_size, in_channels, out_H, out_W), device=x.device, dtype=x.dtype)
        grid = (total_bc, num_oh_tiles, num_ow_tiles)
        _avg_pool2d_kernel[grid](
            y, out,
            in_channels, in_H, in_W, out_H, out_W,
            pool_H, pool_W,
            BLOCK_OH=BLOCK_OH,
            BLOCK_OW=BLOCK_OW,
        )
        return out
