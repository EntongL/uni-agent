import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool2d_relu_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    PATCH_H: tl.constexpr,
    PATCH_W: tl.constexpr,
):
    """Each program computes one output element (n, c, oh, ow)."""
    pid = tl.program_id(0)
    # decode (n, c, oh, ow) from linear pid
    # layout: ((n*C + c)*OH + oh)*OW + ow
    ow = pid % OW
    tmp = pid // OW
    oh = tmp % OH
    tmp2 = tmp // OH
    c = tmp2 % C
    n = tmp2 // C

    # compute input region boundaries for adaptive avg pool2d
    h_start = (oh * H) // OH
    h_end = ((oh + 1) * H + OH - 1) // OH  # ceil
    w_start = (ow * W) // OW
    w_end = ((ow + 1) * W + OW - 1) // OW  # ceil

    # number of input elements in this patch
    ph = h_end - h_start
    pw = w_end - w_start

    # base pointer for this (n, c) slice
    base = x_ptr + (n * C + c) * H * W

    # load the patch using compile-time sized tiles with masking
    row_offsets = h_start + tl.arange(0, PATCH_H)
    col_offsets = w_start + tl.arange(0, PATCH_W)
    # 2D pointer: base + row*W + col
    ptrs = base + row_offsets[:, None] * W + col_offsets[None, :]
    mask_h = tl.arange(0, PATCH_H) < ph
    mask_w = tl.arange(0, PATCH_W) < pw
    mask = mask_h[:, None] & mask_w[None, :]
    vals = tl.load(ptrs, mask=mask, other=0.0)

    total = tl.sum(vals)
    count = (ph * pw).to(x_ptr.dtype.element_ty)
    result = total / count
    result = tl.maximum(result, tl.zeros((), dtype=x_ptr.dtype.element_ty))

    out_idx = ((n * C + c) * OH + oh) * OW + ow
    tl.store(out_ptr + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.OH, self.OW = output_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        OH, OW = self.OH, self.OW

        # Determine max patch dimensions
        max_ph = 0
        max_pw = 0
        for oh in range(OH):
            hs = (oh * H) // OH
            he = ((oh + 1) * H + OH - 1) // OH
            max_ph = max(max_ph, he - hs)
        for ow in range(OW):
            ws = (ow * W) // OW
            we = ((ow + 1) * W + OW - 1) // OW
            max_pw = max(max_pw, we - ws)

        # next power of 2 for triton constexpr
        PATCH_H = triton.next_power_of_2(max_ph)
        PATCH_W = triton.next_power_of_2(max_pw)

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        total_programs = N * C * OH * OW
        grid = (total_programs,)

        _adaptive_avg_pool2d_relu_kernel[grid](
            x, out,
            N, C, H, W, OH, OW,
            PATCH_H, PATCH_W,
        )

        return out
