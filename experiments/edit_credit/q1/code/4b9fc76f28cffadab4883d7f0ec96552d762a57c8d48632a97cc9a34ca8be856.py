import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_maxpool_kernel(
    x_ptr, out_ptr,
    H, W, C,
    NUM_OW,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # Each program handles a BLOCK_H x BLOCK_W output tile for one (b, c)
    # grid: (B * C, H//2 // BLOCK_H, W//2 // BLOCK_W)
    pid_bc = tl.program_id(0)
    oh0 = tl.program_id(1) * BLOCK_H
    ow0 = tl.program_id(2) * BLOCK_W

    b = pid_bc // C
    c = pid_bc % C

    base = x_ptr + ((b * C) + c) * H * W
    out_base = out_ptr + ((b * C) + c) * (H // 2) * (W // 2)

    ih0 = oh0 * 2
    iw0 = ow0 * 2

    # Load input tile of size [2*BLOCK_H, 2*BLOCK_W]
    in_rows = tl.arange(0, 2 * BLOCK_H)
    in_cols = tl.arange(0, 2 * BLOCK_W)
    in_block = tl.load(base + (ih0 + in_rows)[:, None] * W + (iw0 + in_cols)[None, :])

    # Hardtanh: clamp to [-1, 1]
    in_block = tl.minimum(tl.maximum(in_block, -1.0), 1.0)

    # Max pool 2x2: reshape to [BLOCK_H, 2, BLOCK_W, 2], max over axes 1 and 3
    reshaped = tl.reshape(in_block, (BLOCK_H, 2, BLOCK_W, 2))
    result = tl.max(reshaped, axis=1)
    result = tl.max(result, axis=2)

    out_rows = tl.arange(0, BLOCK_H)
    out_cols = tl.arange(0, BLOCK_W)
    tl.store(out_base + (oh0 + out_rows)[:, None] * (W // 2) + (ow0 + out_cols)[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C, H // 2, W // 2), dtype=x.dtype, device=x.device)
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (B * C, H // 2 // BLOCK_H, W // 2 // BLOCK_W)
        _hardtanh_maxpool_kernel[grid](x, out, H, W, C, W // 2 // BLOCK_W, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
