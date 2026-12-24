import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_maxpool2d_kernel(
    x_ptr,          # input tensor, shape (B, C, H, W)
    out_ptr,        # output tensor, shape (B, C, H//2, W//2)
    B, C, H, W,     # input spatial dims
    HOUT, WOUT,     # output spatial dims (H//2, W//2)
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Each program handles a tile of the output for one (b, c) plane.
    b = tl.program_id(0)
    c = tl.program_id(1)
    oh0 = tl.program_id(2) * BLOCK_H   # output row start
    ow0 = tl.program_id(3) * BLOCK_W   # output col start

    oh_off = oh0 + tl.arange(0, BLOCK_H)
    ow_off = ow0 + tl.arange(0, BLOCK_W)

    # input rows/cols for the 2x2 block: rows 2*oh, 2*oh+1 ; cols 2*ow, 2*ow+1
    in_row0 = 2 * oh_off
    in_col0 = 2 * ow_off

    base = x_ptr + (b * C + c) * H * W

    # Build 2x2 gather offsets for each output element.
    # For output (oh, ow): inputs at (2*oh, 2*ow), (2*oh, 2*ow+1), (2*oh+1, 2*ow), (2*oh+1, 2*ow+1)
    # We load a (BLOCK_H, 2*BLOCK_W) region and a (2*BLOCK_H, BLOCK_W) region approach.
    # Simpler: load four (BLOCK_H, BLOCK_W) tiles.

    rmask_h = oh_off < HOUT
    rmask_w = ow_off < WOUT
    mask2d = rmask_h[:, None] & rmask_w[None, :]

    # tile A: rows 2*oh, cols 2*ow
    a_row = (2 * oh_off)[:, None] * W + (2 * ow_off)[None, :]
    # tile B: rows 2*oh, cols 2*ow+1
    b_row = (2 * oh_off)[:, None] * W + (2 * ow_off + 1)[None, :]
    # tile C: rows 2*oh+1, cols 2*ow
    c_row = (2 * oh_off + 1)[:, None] * W + (2 * ow_off)[None, :]
    # tile D: rows 2*oh+1, cols 2*ow+1
    d_row = (2 * oh_off + 1)[:, None] * W + (2 * ow_off + 1)[None, :]

    va = tl.load(base + a_row, mask=mask2d, other=float('-inf'))
    vb = tl.load(base + b_row, mask=mask2d, other=float('-inf'))
    vc = tl.load(base + c_row, mask=mask2d, other=float('-inf'))
    vd = tl.load(base + d_row, mask=mask2d, other=float('-inf'))

    # Hardtanh clamp to [-1, 1]
    va = tl.clamp(va, -1.0, 1.0)
    vb = tl.clamp(vb, -1.0, 1.0)
    vc = tl.clamp(vc, -1.0, 1.0)
    vd = tl.clamp(vd, -1.0, 1.0)

    m = tl.maximum(tl.maximum(va, vb), tl.maximum(vc, vd))

    out_base = out_ptr + (b * C + c) * HOUT * WOUT
    out_off = oh_off[:, None] * WOUT + ow_off[None, :]
    tl.store(out_base + out_off, m, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HOUT = H // 2
        WOUT = W // 2
        out = torch.empty((B, C, HOUT, WOUT), device=x.device, dtype=x.dtype)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (
            B,
            C,
            triton.cdiv(HOUT, BLOCK_H),
            triton.cdiv(WOUT, BLOCK_W),
        )
        _hardtanh_maxpool2d_kernel[grid](
            x, out, B, C, H, W, HOUT, WOUT,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
