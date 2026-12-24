import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_maxpool2d_kernel(
    x_ptr,          # input tensor, shape (B, C, H, W)
    out_ptr,        # output tensor, shape (B, C, H//2, W//2)
    C, H, W,        # input channel/spatial dims
    HOUT, WOUT,     # output spatial dims (H//2, W//2)
    plane_elems_in,   # H * W
    plane_elems_out,  # HOUT * WOUT
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # axis0 = flattened (b, c) plane index ; axis1 = output row tile ; axis2 = output col tile
    plane = tl.program_id(0)
    oh0 = tl.program_id(1) * BLOCK_H   # output row start
    ow0 = tl.program_id(2) * BLOCK_W   # output col start

    oh_off = oh0 + tl.arange(0, BLOCK_H)
    ow_off = ow0 + tl.arange(0, BLOCK_W)

    rmask_h = oh_off < HOUT
    rmask_w = ow_off < WOUT
    mask2d = rmask_h[:, None] & rmask_w[None, :]

    base = x_ptr + plane * plane_elems_in

    # 2x2 gather offsets for each output element (rows/cols doubled)
    a_off = (2 * oh_off)[:, None] * W + (2 * ow_off)[None, :]
    b_off = (2 * oh_off)[:, None] * W + (2 * ow_off + 1)[None, :]
    c_off = (2 * oh_off + 1)[:, None] * W + (2 * ow_off)[None, :]
    d_off = (2 * oh_off + 1)[:, None] * W + (2 * ow_off + 1)[None, :]

    va = tl.load(base + a_off, mask=mask2d, other=float('-inf'))
    vb = tl.load(base + b_off, mask=mask2d, other=float('-inf'))
    vc = tl.load(base + c_off, mask=mask2d, other=float('-inf'))
    vd = tl.load(base + d_off, mask=mask2d, other=float('-inf'))

    # Hardtanh clamp to [-1, 1]
    va = tl.clamp(va, -1.0, 1.0)
    vb = tl.clamp(vb, -1.0, 1.0)
    vc = tl.clamp(vc, -1.0, 1.0)
    vd = tl.clamp(vd, -1.0, 1.0)

    m = tl.maximum(tl.maximum(va, vb), tl.maximum(vc, vd))

    out_base = out_ptr + plane * plane_elems_out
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
            B * C,
            triton.cdiv(HOUT, BLOCK_H),
            triton.cdiv(WOUT, BLOCK_W),
        )
        _hardtanh_maxpool2d_kernel[grid](
            x, out, C, H, W, HOUT, WOUT,
            H * W, HOUT * WOUT,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
