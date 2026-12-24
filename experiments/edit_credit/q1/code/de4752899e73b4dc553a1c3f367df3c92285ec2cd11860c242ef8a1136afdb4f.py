import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_triu_avgpool_kernel(
    X_ptr, OUT_ptr,
    in_channels, in_H, in_W, out_H, out_W,
    pool_H, pool_W,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """
    Fused triu + adaptive avg pool2d kernel.
    Grid: (total_bc, num_h_tiles, num_w_tiles)
    Each program processes a (BLOCK_H x BLOCK_W) tile of the INPUT spatial domain
    for one (b, c) plane, accumulating into the appropriate output bins.

    Actually, let's use a different strategy: each program handles a tile of OUTPUT
    positions and loads the corresponding input window with triu masking.
    """
    pid_bc = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    pid_b = pid_bc // in_channels
    pid_c = pid_bc % in_channels

    # This program handles output tile starting at (pid_m * BLOCK_OUT_H, pid_n * BLOCK_OUT_W)
    # But let's use a flat approach over output spatial dims
    # Actually let's just do: each program handles one output row-tile for all cols
    # No, let's keep it simple: 2D output tile

    # Let me use BLOCK_H and BLOCK_W as the output tile size
    out_h_start = pid_m * BLOCK_H
    out_w_start = pid_n * BLOCK_W

    oh_off = tl.arange(0, BLOCK_H)  # (BLOCK_H,)
    ow_off = tl.arange(0, BLOCK_W)  # (BLOCK_W,)

    oh_abs = out_h_start + oh_off  # (BLOCK_H,)
    ow_abs = out_w_start + ow_off  # (BLOCK_W,)

    valid_h = oh_abs < out_H
    valid_w = ow_abs < out_W
    valid_2d = valid_h[:, None] & valid_w[None, :]  # (BLOCK_H, BLOCK_W)

    # For each output (oh, ow), input window is [oh*pool_H : (oh+1)*pool_H, ow*pool_W : (ow+1)*pool_W]
    # We need to sum x[triu_masked] over this window

    # Base pointer for this (b,c) plane
    plane_base = X_ptr + pid_bc * (in_H * in_W)

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=X_ptr.dtype.element_ty)

    # For each offset in the pool window
    for dh in tl.range(0, pool_H):
        for dw in tl.range(0, pool_W):
            # Input row for each output-h: oh_abs * pool_H + dh
            # Input col for each output-w: ow_abs * pool_W + dw
            irow = oh_abs * pool_H + dh  # (BLOCK_H,)
            icol = ow_abs * pool_W + dw  # (BLOCK_W,)

            # 2D gather: (BLOCK_H, BLOCK_W)
            ptr_offsets = irow[:, None] * in_W + icol[None, :]  # (BLOCK_H, BLOCK_W)
            vals = tl.load(plane_base + ptr_offsets, mask=valid_2d, other=0.0)

            # triu mask on the FULL input coordinates: icol >= irow
            # irow expanded: (BLOCK_H, 1), icol expanded: (1, BLOCK_W)
            triu_m = (icol[None, :] >= irow[:, None])  # (BLOCK_H, BLOCK_W)

            acc += tl.where(triu_m & valid_2d, vals, 0.0)

    # Normalize
    div_val = pool_H * pool_W
    result = acc / div_val

    # Store to output
    out_plane_base = OUT_ptr + pid_bc * (out_H * out_W)
    out_ptrs = out_plane_base + oh_abs[:, None] * out_W + ow_abs[None, :]
    tl.store(out_ptrs, result, mask=valid_2d)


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

        # Output tile size
        BLOCK_H = 8
        BLOCK_W = 8

        num_h_tiles = triton.cdiv(out_H, BLOCK_H)
        num_w_tiles = triton.cdiv(out_W, BLOCK_W)

        out = torch.empty((batch_size, in_channels, out_H, out_W), device=x.device, dtype=x.dtype)

        grid = (total_bc, num_h_tiles, num_w_tiles)
        _fused_triu_avgpool_kernel[grid](
            x, out,
            in_channels, in_H, in_W, out_H, out_W,
            pool_H, pool_W,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
