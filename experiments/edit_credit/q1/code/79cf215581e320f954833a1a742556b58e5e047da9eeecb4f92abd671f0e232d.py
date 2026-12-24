import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator semantics (reference):
#   tril_x   = torch.tril(x)            # over last 2 dims (H, W): keep h >= w, else -inf
#   max_x    = torch.maximum(x, tril_x) # below/on diag -> x ; above diag -> max(x, -inf) = x
#   out      = max_x * scaling_factor
# ---------------------------------------------------------------------------


@triton.jit
def _trilmax_scaled_kernel(
    x_ptr,
    out_ptr,
    scaling_factor,
    N,          # number of independent 2D planes (batch * channels)
    H,
    W,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    pid = tl.program_id(0)

    row0 = pid * BH
    if row0 >= H:
        return

    row = row0 + tl.arange(0, BH)
    row_mask = row < H
    plane_base = x_ptr + pid * H * W
    out_base = out_ptr + pid * H * W

    # Iterate over width tiles so each program covers its BH rows across all W.
    for w0 in tl.range(0, W, BW):
        col = w0 + tl.arange(0, BW)
        col_mask = col < W

        full_mask = row_mask[:, None] & col_mask[None, :]
        off = row[:, None] * W + col[None, :]
        xv = tl.load(plane_base + off, mask=full_mask, other=float('-inf'))

        tri_mask = row[:, None] >= col[None, :]
        tril_x = tl.where(tri_mask & full_mask, xv, float('-inf'))
        max_x = tl.maximum(xv, tril_x)
        ov = max_x * scaling_factor

        tl.store(out_base + off, ov, mask=full_mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.in_channels = in_channels
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        B, C, H, W = x.shape
        out = torch.empty_like(x)

        if H <= 0 or W <= 0 or B * C <= 0:
            return out

        sf = float(self.scaling_factor)
        BH = min(_next_pow2(16), H)
        BW = min(_next_pow2(32), W)
        grid = (B * C * ((H + BH - 1) // BH),)
        _trilmax_scaled_kernel[grid](
            x, out, sf, B * C, H, W, BH=BH, BW=BW,
        )
        return out
