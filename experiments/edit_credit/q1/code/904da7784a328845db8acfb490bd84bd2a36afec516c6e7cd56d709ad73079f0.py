import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixelshuffle_sum_kernel(
    X_ptr, OUT_ptr,
    B, C, H, W,
    r,  # upscale_factor
    C_out,  # C // (r*r)
    H_out,  # H * r
    W_out,  # W * r
    TILE_Y: tl.constexpr,
    TILE_X: tl.constexpr,
    TILE_C: tl.constexpr,
):
    pid_by = tl.program_id(0)
    pid_bx = tl.program_id(1)
    pid_b = tl.program_id(2)

    # Each program handles a tile of (y, x) output positions for one batch element
    y_start = pid_by * TILE_Y
    x_start = pid_bx * TILE_X

    y_offsets = y_start + tl.arange(0, TILE_Y)
    x_offsets = x_start + tl.arange(0, TILE_X)

    # Compute input spatial coords and sub-pixel offsets
    h = y_offsets // r
    w = x_offsets // r
    dh = y_offsets % r
    dw = x_offsets % r

    # We need to sum over c_out in [0, C_out)
    # For each c_out, input channel = c_out * r*r + dh * r + dw
    # Input spatial = (h, w)
    # We loop over c_out in tiles of TILE_C

    acc = tl.zeros((TILE_Y, TILE_X), dtype=X_ptr.dtype.element_ty)

    for c0 in range(0, C_out, TILE_C):
        c_offsets = c0 + tl.arange(0, TILE_C)
        # channel index for each (c_out, y, x) combination
        # in_ch[c, iy, ix] = c * r*r + dh[iy] * r + dw[ix]
        # We need to load X[b, in_ch, h[iy], w[ix]] for each c
        # Shape: (TILE_C, TILE_Y, TILE_X)
        # in_ch = c_offsets[:, None, None] * (r * r) + dh[None, :, None] * r + dw[None, None, :]
        in_ch = c_offsets[:, None, None] * (r * r) + dh[None, :, None] * r + dw[None, None, :]
        # h and w are per (y, x) position
        # h[iy, ix] but h depends only on y, w depends only on x
        # Actually h = y//r depends on y only, w = x//r depends on x only
        # So h_bcast = h[:, None] broadcast to (TILE_Y, 1) then to (TILE_Y, TILE_X)
        # w_bcast = w[None, :] broadcast to (1, TILE_X) then to (TILE_Y, TILE_X)

        # Load: X_ptr + b*C*H*W + in_ch*H*W + h_bcast*W + w_bcast
        # We need 3D indexing: (TILE_C, TILE_Y, TILE_X)
        # X is (B, C, H, W) contiguous
        # offset = b*C*H*W + in_ch*H*W + h_elem*W + w_elem
        # h_elem depends on iy only, w_elem depends on ix only

        h_2d = h[:, None]  # (TILE_Y, 1)
        w_2d = w[None, :]  # (1, TILE_X)

        # For each (c, iy, ix): offset = b*C*H*W + in_ch[c,iy,ix]*H*W + h[iy]*W + w[ix]
        # h[iy] is same for all ix, w[ix] is same for all iy
        # Let's compute: base = b*C*H*W
        # addr = base + in_ch * H*W + h_2d_expanded * W + w_2d_expanded
        # in_ch shape (TILE_C, TILE_Y, TILE_X)
        # h_2d needs to be (1, TILE_Y, 1) to broadcast
        # w_2d needs to be (1, 1, TILE_X) to broadcast

        h_3d = h[:, None, None]  # (TILE_Y, 1, 1) -> need (1, TILE_Y, 1)
        # Actually h depends on iy (y index), so h_3d should be (1, TILE_Y, 1)
        h_3d = h[None, :, None]  # (1, TILE_Y, 1)
        w_3d = w[None, None, :]  # (1, 1, TILE_X)

        base_off = pid_b * C * H * W
        # in_ch: (TILE_C, TILE_Y, TILE_X)
        # h_3d * W: (1, TILE_Y, 1)
        # w_3d: (1, 1, TILE_X)
        offsets = base_off + in_ch * (H * W) + h_3d * W + w_3d

        # Load values: (TILE_C, TILE_Y, TILE_X)
        vals = tl.load(X_ptr + offsets)

        # Sum over c dimension (axis 0)
        acc += tl.sum(vals, axis=0)

    # Store: OUT[b, 0, y, x]
    # OUT shape: (B, 1, H_out, W_out)
    out_offsets = pid_b * H_out * W_out + y_offsets[:, None] * W_out + x_offsets[None, :]
    tl.store(OUT_ptr + out_offsets, acc)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x):
        B, C, H, W = x.shape
        r = self.r
        r2 = r * r
        C_out = C // r2
        H_out = H * r
        W_out = W * r

        out = torch.empty((B, 1, H_out, W_out), device=x.device, dtype=x.dtype)

        TILE_Y = 8
        TILE_X = 8
        TILE_C = 32

        grid_y = triton.cdiv(H_out, TILE_Y)
        grid_x = triton.cdiv(W_out, TILE_X)

        _pixelshuffle_sum_kernel[(grid_y, grid_x, B)](
            x, out,
            B, C, H, W,
            r,
            C_out,
            H_out, W_out,
            TILE_Y=TILE_Y,
            TILE_X=TILE_X,
            TILE_C=TILE_C,
        )

        return out
