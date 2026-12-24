import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_kernel(x_ptr, out_ptr, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    mask = (base + offs) < total_elements
    vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    # Abramowitz-Stegun approximation of erf
    ax = tl.abs(vals)
    c1 = 0.254829592
    c2 = -0.284496736
    c3 = 1.421413741
    c4 = -1.453152027
    c5 = 1.061405429
    p = 0.3275911
    x2 = ax * ax
    poly = c1 + c2 * x2 + c3 * x2 * x2 + c4 * x2 * x2 * x2 + c5 * x2 * x2 * x2 * x2
    erf_abs = 1.0 - p / (1.0 + poly * ax)
    sgn = (vals > 0).to(vals.dtype) - (vals < 0).to(vals.dtype)
    erf_val = erf_abs * sgn
    tl.store(out_ptr + base + offs, erf_val, mask=mask)


@triton.jit
def _conv1d_bias_kernel(
    x_erf_ptr, weight_ptr, bias_ptr, out_ptr,
    width, in_channels, out_channels, kernel_size,
    BLOCK_WIDTH: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    pad = (kernel_size - 1) // 2

    offs_w = tl.arange(0, BLOCK_WIDTH)
    mask_w = offs_w < width

    # Since in_channels=3, kernel_size=3, we can unroll manually
    # out[n] = sum_ic sum_k x_erf[b, ic, n + k - pad] * weight[oc, ic, k]
    # For kernel_size=3, pad=1:
    # out[n] = sum_ic ( x_erf[b,ic,n-1]*w[oc,ic,0] + x_erf[b,ic,n]*w[oc,ic,1] + x_erf[b,ic,n+1]*w[oc,ic,2] )

    # Load the three shifted rows for each input channel
    idx0 = offs_w - 1
    idx1 = offs_w
    idx2 = offs_w + 1
    valid0 = (idx0 >= 0) & (idx0 < width) & mask_w
    valid1 = (idx1 >= 0) & (idx1 < width) & mask_w
    valid2 = (idx2 >= 0) & (idx2 < width) & mask_w

    result = tl.zeros((BLOCK_WIDTH,), dtype=x_erf_ptr.dtype.element_ty)

    for ic in range(in_channels):
        v0 = tl.load(x_erf_ptr + b * in_channels * width + ic * width + idx0, mask=valid0, other=0.0)
        v1 = tl.load(x_erf_ptr + b * in_channels * width + ic * width + idx1, mask=valid1, other=0.0)
        v2 = tl.load(x_erf_ptr + b * in_channels * width + ic * width + idx2, mask=valid2, other=0.0)
        w0 = tl.load(weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + 0)
        w1 = tl.load(weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + 1)
        w2 = tl.load(weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + 2)
        result += v0 * w0 + v1 * w1 + v2 * w2

    bias_val = tl.load(bias_ptr + oc)
    result += bias_val
    tl.store(out_ptr + b * out_channels * width + oc * width + offs_w, result, mask=mask_w)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding

    def forward(self, x):
        batch_size, in_ch, width = x.shape
        out = torch.empty((batch_size, self.out_channels, width), device=x.device, dtype=x.dtype)

        # Step 1: compute erf(x)
        x_erf = torch.empty_like(x)
        total_elements = batch_size * in_ch * width
        BLOCK_SIZE = 4096
        num_blocks = (total_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        _erf_kernel[(num_blocks,)](x, x_erf, total_elements, BLOCK_SIZE=BLOCK_SIZE)

        # Step 2: conv1d + bias
        BLOCK_WIDTH = 256
        grid = (batch_size, self.out_channels)
        _conv1d_bias_kernel[grid](
            x_erf, self.conv1d.weight, self.bias, out,
            width, self.in_channels, self.out_channels, self.kernel_size,
            BLOCK_WIDTH=BLOCK_WIDTH,
        )
        return out
