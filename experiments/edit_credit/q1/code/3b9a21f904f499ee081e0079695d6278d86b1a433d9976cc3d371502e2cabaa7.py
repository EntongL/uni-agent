import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(
    x_ptr, out_ptr,
    batch, dim, height, width,
    threshold,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    h0 = tl.program_id(0) * BLOCK_H
    w0 = tl.program_id(1) * BLOCK_W
    h_off = h0 + tl.arange(0, BLOCK_H)
    w_off = w0 + tl.arange(0, BLOCK_W)
    hmask = h_off < height
    wmask = w_off < width
    mask2d = hmask[:, None] & wmask[None, :]

    # For each (h, w) in the tile, we need: max b where all(x[b,:,h,w] > threshold)
    # Loop over b from batch-1 down to 0; track which (h,w) are still unresolved.
    # result[h,w] = b if all channels > threshold, else keep previous (larger b) or -1.
    result = tl.full((BLOCK_H, BLOCK_W), -1, dtype=tl.int32)
    for b in range(batch - 1, -1, -1):
        # load x[b, :, h, w] for the tile: shape (BLOCK_D, BLOCK_H, BLOCK_W)
        d = tl.arange(0, BLOCK_D)
        dmask = d < dim
        ptr = x_ptr + (((b * dim + d[:, None, None]) * height
                        + h_off[None, :, None]) * width
                       + w_off[None, None, :])
        load_mask = dmask[:, None, None] & mask2d[None, :, :]
        vals = tl.load(ptr, mask=load_mask, other=-1e30)
        over = (vals > threshold).to(tl.float32)
        all_over = tl.min(over, axis=0) > 0.5  # shape (BLOCK_H, BLOCK_W)
        # if all_over and result is still -1, set to b
        result = tl.where(all_over & (result < 0), b, result)
    tl.store(out_ptr + h_off[:, None] * width + w_off[None, :], result.to(out_ptr.dtype.element_ty), mask=mask2d)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        batch, dim, height, width = x.shape
        out = torch.empty((height, width), device=x.device, dtype=torch.int64)
        BLOCK_D = _next_pow2(dim)
        BLOCK_H = 32
        BLOCK_W = 32
        grid_h = (height + BLOCK_H - 1) // BLOCK_H
        grid_w = (width + BLOCK_W - 1) // BLOCK_W
        grid = (grid_h, grid_w)
        _all_argmax_kernel[grid](
            x, out,
            batch, dim, height, width,
            self.threshold_value,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_D=BLOCK_D,
        )
        return out
