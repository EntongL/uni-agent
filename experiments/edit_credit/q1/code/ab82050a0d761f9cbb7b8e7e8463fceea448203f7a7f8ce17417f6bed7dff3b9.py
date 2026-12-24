import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_gather_kernel(
    x_ptr,
    indices_ptr,
    out_ptr,
    in_channels,
    height,
    width,
    kernel_size,
    dilation,
    padding,
    out_w,
    out_l,
    num_c,
):
    # pid0 -> batch, pid1 -> out_channel (c * k * k); loop over output locations
    b = tl.program_id(0)
    oc = tl.program_id(1)

    j = oc % kernel_size
    tmp = oc // kernel_size
    i = tmp % kernel_size
    c = tmp // kernel_size

    base = b * (in_channels * height * width)
    xbase = x_ptr + base + c * (height * width)

    k_idx = tl.load(indices_ptr + (b * num_c + oc) * 1)

    l0 = tl.program_id(2)
    num = tl.num_programs(2)
    for l in range(l0, out_l, num):
        oh = l // out_w
        ow = l % out_w
        src_h = oh * dilation + (j - padding)
        src_w = ow * dilation + (i - padding)
        valid = (src_h >= 0) & (src_h < height) & (src_w >= 0) & (src_w < width)
        val = tl.load(xbase + src_h * width + src_w, mask=valid, other=0.0)
        tl.store(out_ptr + (b * num_c + oc) * out_l + k_idx, val, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, dilation, padding, unfold_shape):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.unfold_shape = unfold_shape

    def forward(self, x, indices):
        b, c, h, w = x.shape
        k = self.kernel_size
        d = self.dilation
        p = self.padding
        out_w = w + 2 * p - d * (k - 1)
        out_l = out_w * out_w
        num_c = c * k * k
        out = torch.empty((b, num_c, out_l), device=x.device, dtype=x.dtype)

        grid = (b, num_c, 256)
        _unfold_gather_kernel[grid](
            x, indices, out,
            c, h, w, k, d, p, out_w, out_l, num_c,
            num_warps=4,
        )
        return out
