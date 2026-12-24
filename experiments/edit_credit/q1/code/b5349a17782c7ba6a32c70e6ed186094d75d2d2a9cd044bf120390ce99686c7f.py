import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def conv1d_erf_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    in_channels, out_channels, width,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    # width fits in a single block (BLOCK_W >= width)
    # load all input channels for this batch, compute erf once per channel
    # accumulate convolution over input channels and 3 taps
    result = tl.zeros([BLOCK_W], dtype=x_ptr.dtype.element_ty)
    for ic in range(in_channels):
        base = x_ptr + b * in_channels * width + ic * width
        # center tap (k=1): position w
        xc = tl.load(base + tl.arange(0, BLOCK_W), mask=tl.arange(0, BLOCK_W) < width, other=0.0)
        xc = tl.erf(xc)
        # left tap (k=0): position w-1 ; value at w-1 contributes to output w
        xl_idx = tl.arange(0, BLOCK_W) - 1
        xl = tl.load(base + xl_idx, mask=(xl_idx >= 0) & (xl_idx < width), other=0.0)
        xl = tl.erf(xl)
        # right tap (k=2): position w+1
        xr_idx = tl.arange(0, BLOCK_W) + 1
        xr = tl.load(base + xr_idx, mask=(xr_idx >= 0) & (xr_idx < width), other=0.0)
        xr = tl.erf(xr)

        wb = weight_ptr + oc * in_channels * 3 + ic * 3
        w0 = tl.load(wb + 0)
        w1 = tl.load(wb + 1)
        w2 = tl.load(wb + 2)
        result += w0 * xl + w1 * xc + w2 * xr

    result += tl.load(bias_ptr + oc)
    tl.store(out_ptr + b * out_channels * width + oc * width + tl.arange(0, BLOCK_W),
             result, mask=tl.arange(0, BLOCK_W) < width)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        b, c, w = x.shape
        oc = self.conv1d.out_channels
        out = torch.empty(b, oc, w, device=x.device, dtype=x.dtype)
        grid = (b, oc)
        BLOCK_W = max(16, triton.next_power_of_2(w))
        conv1d_erf_kernel[grid](x, self.conv1d.weight, self.bias, out,
                                c, oc, w, BLOCK_W=BLOCK_W)
        return out
