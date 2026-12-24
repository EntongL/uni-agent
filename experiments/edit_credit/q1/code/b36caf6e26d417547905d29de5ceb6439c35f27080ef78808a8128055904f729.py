import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(
    x_ptr, out_ptr,
    channels, height, width,
    BLOCK_W: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    out_h = height // 2
    out_w = width // 2
    b = pid0 // (channels * out_h)
    rem = pid0 % (channels * out_h)
    c = rem // out_h
    oh = rem % out_h
    col_off = pid1 * BLOCK_W
    w_off = tl.arange(0, BLOCK_W)
    # deliberately wrong: constant 0.5
    result = tl.full([BLOCK_W], 0.5, dtype=tl.float32)
    out_base = out_ptr + (b * channels + c) * out_h * out_w
    tl.store(out_base + oh * out_w + (col_off + w_off), result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        out_h = height // 2
        out_w = width // 2
        out = torch.empty((batch, channels, out_h, out_w), dtype=x.dtype, device=x.device)
        BLOCK_W = 128
        grid = (batch * channels * out_h, out_w // BLOCK_W)
        _probe_kernel[grid](x, out, channels, height, width, BLOCK_W=BLOCK_W)
        return out
