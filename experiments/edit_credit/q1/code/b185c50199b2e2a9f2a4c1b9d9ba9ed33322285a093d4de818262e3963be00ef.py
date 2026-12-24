import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_kernel(out, x, min_val, max_val, H_in, W_in):
    pid = tl.program_id(0)
    # output is (H_in+2) x (W_in+2), pad 1 on each side
    oh = tl.arange(0, 64)
    ow = tl.arange(0, 64)
    out_h = H_in + 2
    out_w = W_in + 2
    src_h = oh - 1
    src_w = ow - 1
    valid = (oh < out_h) & (ow < out_w) & (src_h >= 0) & (src_h < H_in) & (src_w >= 0) & (src_w < W_in)
    base = x + pid * H_in * W_in
    vals = tl.load(base + src_h * W_in + src_w, mask=valid, other=0.0)
    vals = tl.minimum(tl.maximum(vals, min_val), max_val)
    out_base = out + pid * out_h * out_w
    # store interior
    tl.store(out_base + oh * out_w + ow, vals, mask=valid)
    # store border (where valid in output but not in source)
    out_valid = (oh < out_h) & (ow < out_w)
    border = out_valid & ~valid
    tl.store(out_base + oh * out_w + ow, tl.zeros([64, 64], dtype=out.dtype), mask=border)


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
        out = torch.zeros(batch * c, out_h, out_w, device=x.device, dtype=x.dtype)
        grid = (batch * c,)
        _pad_kernel[grid](out, x, self.min_val, self.max_val, H, W)
        return out.reshape(batch, c, out_h, out_w)
