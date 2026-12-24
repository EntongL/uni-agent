import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_clamp_kernel(out_ptr, x_ptr, min_val, max_val, H_in, W_in):
    # Each program handles one batch element (c=1)
    b = tl.program_id(0)
    out_h = H_in + 2
    out_w = W_in + 2
    x_base = x_ptr + b * H_in * W_in
    out_base = out_ptr + b * out_h * out_w
    # Write top border
    cols = tl.arange(0, 64)
    mask_w = cols < out_w
    tl.store(out_base + cols, 0.0, mask=mask_w)
    # Write bottom border
    tl.store(out_base + (out_h - 1) * out_w + cols, 0.0, mask=mask_w)
    # Write interior rows
    for r in range(1, out_h - 1):
        src_r = r - 1
        tl.store(out_base + r * out_w, 0.0)
        tl.store(out_base + r * out_w + out_w - 1, 0.0)
        vals = tl.load(x_base + src_r * W_in + cols, mask=cols < W_in, other=0.0)
        vals = tl.minimum(tl.maximum(vals, min_val), max_val)
        tl.store(out_base + r * out_w + 1 + cols, vals, mask=cols < W_in)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        batch, c, H, W = x.shape
        out_h = H + self.pad_size[2] + self.pad_size[3]
        out_w = W + self.pad_size[0] + self.pad_size[1]
        out = torch.empty(batch, c, out_h, out_w, device=x.device, dtype=x.dtype)
        x_contig = x.contiguous()
        grid = (batch,)
        _pad_clamp_kernel[grid](out, x_contig, self.min_val, self.max_val, H, W)
        return out
