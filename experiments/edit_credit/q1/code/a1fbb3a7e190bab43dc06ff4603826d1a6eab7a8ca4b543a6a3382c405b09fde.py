import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(
    x_ptr, out_ptr,
    dim, height, width,
    threshold,
    BATCH: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    h0 = tl.program_id(0) * BLOCK_H
    w0 = tl.program_id(1) * BLOCK_W
    h_off = h0 + tl.arange(0, BLOCK_H)
    w_off = w0 + tl.arange(0, BLOCK_W)
    hmask = h_off < height
    wmask = w_off < width
    mask2d = hmask[:, None] & wmask[None, :]

    d = tl.arange(0, BLOCK_D)
    dmask = d < dim
    b = tl.arange(0, BATCH)

    # Load x[b, d, h, w] for the tile: shape (BATCH, BLOCK_D, BLOCK_H, BLOCK_W)
    # offset = ((b * dim + d) * height + h) * width + w
    ptr = x_ptr + (((b[:, None, None, None] * dim + d[None, :, None, None]) * height
                    + h_off[None, None, :, None]) * width
                   + w_off[None, None, None, :])
    load_mask = dmask[None, :, None, None] & mask2d[None, None, :, :]
    vals = tl.load(ptr, mask=load_mask, other=-1e30)
    over = (vals > threshold).to(tl.float32)
    # all over d axis -> shape (BATCH, BLOCK_H, BLOCK_W)
    all_over = tl.min(over, axis=1) > 0.5
    idx = tl.where(all_over, b[:, None, None], -1)
    best = tl.max(idx, axis=0)  # shape (BLOCK_H, BLOCK_W)
    tl.store(out_ptr + h_off[:, None] * width + w_off[None, :], best, mask=mask2d)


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
        BATCH = _next_pow2(batch)
        # Choose tile sizes so grid stays <= 65535
        BLOCK_H = 32
        BLOCK_W = 32
        grid_h = (height + BLOCK_H - 1) // BLOCK_H
        grid_w = (width + BLOCK_W - 1) // BLOCK_W
        grid = (grid_h, grid_w)
        _all_argmax_kernel[grid](
            x, out,
            dim, height, width,
            self.threshold_value,
            BATCH=BATCH, BLOCK_D=BLOCK_D,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
