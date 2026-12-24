import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _constant_pad2d_kernel(
    x_ptr, out_ptr,
    C, H, W,
    out_h, out_w,
    pad_left,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    idx = tl.program_id(2)

    oh = idx // out_w
    ow = idx % out_w

    ih = oh
    iw = ow - pad_left

    in_bounds = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    x_idx = ((n * C + c) * H + ih) * W + iw
    val = tl.load(x_ptr + x_idx, mask=in_bounds, other=0.0)

    out_idx = ((n * C + c) * out_h + oh) * out_w + ow
    tl.store(out_ptr + out_idx, val)


class ModelNew(nn.Module):
    def __init__(self, pad_size):
        super().__init__()
        # Match nn.ConstantPad2d semantics: only the last two entries are used
        # (left, right). A 4-element list is treated as a single 4-tuple pad.
        if len(pad_size) == 4:
            self.pad_left, self.pad_right = pad_size[2], pad_size[3]
        else:
            self.pad_left, self.pad_right = pad_size

    def forward(self, x):
        N, C, H, W = x.shape
        out_h = H
        out_w = W + self.pad_left + self.pad_right
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        grid = (N, C, out_h * out_w)
        _constant_pad2d_kernel[grid](
            x, out,
            C, H, W,
            out_h, out_w,
            self.pad_left,
        )
        return out
