import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_adaptive_avg_pool2d_kernel(
    X_ptr, OUT_ptr,
    in_channels,
    in_H, in_W,
    out_H, out_W,
    CPOOL_H: tl.constexpr,
    CPOOL_W: tl.constexpr,
    BLOCK_OH: tl.constexpr,
    BLOCK_OW: tl.constexpr,
):
    # Each program handles one (batch, channel) and a 2D tile of output positions
    pid_bc = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    pid_b = pid_bc // in_channels
    pid_c = pid_bc % in_channels

    # Output tile coordinates
    oh_base = pid_oh * BLOCK_OH
    ow_base = pid_ow * BLOCK_OW

    oh_idx = oh_base + tl.arange(0, BLOCK_OH)  # (BLOCK_OH,)
    ow_idx = ow_base + tl.arange(0, BLOCK_OW)  # (BLOCK_OW,)

    # Masks for valid output positions
    mask_oh = oh_idx < out_H
    mask_ow = ow_idx < out_W
    mask_2d = mask_oh[:, None] & mask_ow[None, :]  # (BLOCK_OH, BLOCK_OW)

    # Input spatial start ranges
    h_starts = oh_idx * CPOOL_H  # (BLOCK_OH,)
    w_starts = ow_idx * CPOOL_W  # (BLOCK_OW,)

    # Base pointer offset for X[b, c, :, :]
    bc_offset = pid_b * (in_channels * in_H * in_W) + pid_c * (in_H * in_W)

    # Accumulator: (BLOCK_OH, BLOCK_OW)
    acc = tl.zeros((BLOCK_OH, BLOCK_OW), dtype=X_ptr.dtype.element_ty)

    # Unroll over pool window (CPOOL_H x CPOOL_W)
    for dh in tl.static_range(CPOOL_H):
        for dw in tl.static_range(CPOOL_W):
            # Input coordinates
            ih = h_starts[:, None] + dh  # (BLOCK_OH, 1)
            iw = w_starts[None, :] + dw  # (1, BLOCK_OW)

            # Pointer offsets: (BLOCK_OH, BLOCK_OW)
            offsets = ih * in_W + iw

            ptrs = X_ptr + bc_offset + offsets
            vals = tl.load(ptrs, mask=mask_2d, other=0.0)

            # triu mask: full input col >= full input row
            full_row = h_starts[:, None] + dh   # (BLOCK_OH, 1)
            full_col = w_starts[None, :] + dw   # (1, BLOCK_OW)
            triu_m = full_col >= full_row       # (BLOCK_OH, BLOCK_OW)

            vals = tl.where(triu_m & mask_2d, vals, 0.0)
            acc += vals

    # Average over pool window size
    count = CPOOL_H * CPOOL_W
    result = acc / count

    # Store output
    out_bc_offset = pid_b * (in_channels * out_H * out_W) + pid_c * (out_H * out_W)
    out_offsets = oh_idx[:, None] * out_W + ow_idx[None, :]
    tl.store(OUT_ptr + out_bc_offset + out_offsets, result, mask=mask_2d)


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

        NUM_BC = batch_size * in_channels

        BLOCK_OH = 4
        BLOCK_OW = 4

        NUM_TILES_H = triton.cdiv(out_H, BLOCK_OH)
        NUM_TILES_W = triton.cdiv(out_W, BLOCK_OW)

        out = torch.empty((batch_size, in_channels, out_H, out_W), device=x.device, dtype=x.dtype)

        grid = (NUM_BC, NUM_TILES_H, NUM_TILES_W)
        _triu_adaptive_avg_pool2d_kernel[grid](
            x, out,
            in_channels,
            in_H, in_W,
            out_H, out_W,
            CPOOL_H=pool_H,
            CPOOL_W=pool_W,
            BLOCK_OH=BLOCK_OH,
            BLOCK_OW=BLOCK_OW,
        )
        return out
