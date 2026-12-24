import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan_to_num_kernel(x_ptr, out_ptr, channels, height, width, BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    # sum over dim=1 (channels), keepdim=True -> output shape (batch, 1, height, width)
    # each program handles one batch element's full HxW output
    h_w = height * width
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for c in range(channels):
        for off in tl.range(0, h_w, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < h_w
            vals = tl.load(x_ptr + (batch * channels + c) * h_w + idx, mask=mask, other=0.0)
            total += vals
    # nan_to_num: replace nan with 0, posinf with large, neginf with -large
    total = tl.where(tl.isnan(total), 0.0, total)
    total = tl.where(total == float('inf'), 1.7976931348623157e+308, total)
    total = tl.where(total == float('-inf'), -1.7976931348623157e+308, total)
    for off in tl.range(0, h_w, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < h_w
        tl.store(out_ptr + batch * h_w + idx, total, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        out = torch.empty((batch, 1, height, width), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (batch,)
        _sum_nan_to_num_kernel[grid](x, out, channels, height, width, BLOCK=BLOCK)
        return out
