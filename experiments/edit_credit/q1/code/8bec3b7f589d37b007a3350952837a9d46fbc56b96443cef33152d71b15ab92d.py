import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr, w_ptr, out_ptr,
    C, H, W, HP, WP,
    pad_h, pad_w, value,
    BLOCK: tl.constexpr,
):
    # x: (B, C, H, W), w: (B, C, HP, WP), out: (B, C, HP, WP)
    # Each program handles one (b, c) slice.
    # pid encodes (b, c): b = pid // C, c = pid % C
    pid = tl.program_id(0)
    c = pid % C
    b = pid // C

    # base offsets for this (b, c) slice
    x_base = (b * C + c) * H * W
    w_base = (b * C + c) * HP * WP
    out_base = w_base  # same shape as w

    total = HP * WP
    num_prog = tl.num_programs(0)
    # Each program handles its own slice, so no looping over programs needed
    # but we tile within the slice
    for base in range(0, total, BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        h = idx // WP
        w = idx % WP
        ih = h - pad_h
        iw = w - pad_w
        in_mask = mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        x_val = tl.load(x_ptr + x_base + ih * W + iw, mask=in_mask, other=value)
        w_val = tl.load(w_ptr + w_base + idx, mask=mask, other=0.0)
        result = x_val + w_val * x_val
        tl.store(out_ptr + out_base + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.input_shape = input_shape
        self.weight_shape = weight_shape

    def forward(self, x):
        B, C, H, W = x.shape
        HP = H + 2 * self.pad_height
        WP = W + 2 * self.pad_width
        out = torch.empty((B, C, HP, WP), device=x.device, dtype=x.dtype)

        total_slices = B * C
        BLOCK = 1024
        grid = (total_slices,)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            C, H, W, HP, WP,
            self.pad_height, self.pad_width, self.value,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
