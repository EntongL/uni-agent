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
    out_l,
    num_c,
):
    # pid0 -> batch, pid1 -> out_channel (c * k * k), pid2 -> output location
    b = tl.program_id(0)
    oc = tl.program_id(1)
    l = tl.program_id(2)

    out_h = l // out_l
    out_w = l % out_l

    # unfold column-major within the spatial kernel: j (height) outer, i (width) inner
    j = oc % kernel_size
    tmp = oc // kernel_size
    i = tmp % kernel_size
    c = tmp // kernel_size

    src_h = out_h * dilation + (j - padding)
    src_w = out_w * dilation + (i - padding)

    valid = (src_h >= 0) & (src_h < height) & (src_w >= 0) & (src_w < width)

    base = b * (in_channels * height * width)
    val = tl.load(x_ptr + base + c * (height * width) + src_h * width + src_w,
                  mask=valid, other=0.0)

    # gather index for this (batch, out_channel): indices[b, oc, 0]
    k = tl.load(indices_ptr + (b * num_c + oc) * 1)

    tl.store(out_ptr + (b * num_c + oc) * out_l + k, val, mask=valid)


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
        out_l = (h + 2 * p - d * (k - 1)) * (w + 2 * p - d * (k - 1))
        num_c = c * k * k
        out = torch.empty((b, num_c, out_l), device=x.device, dtype=x.dtype)

        grid = (b, num_c, out_l)
        _unfold_gather_kernel[grid](
            x, indices, out,
            c, h, w, k, d, p, out_l, num_c,
            num_warps=4,
        )
        return out
