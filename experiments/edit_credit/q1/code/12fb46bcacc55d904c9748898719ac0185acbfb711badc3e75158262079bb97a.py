import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _multiply_kernel(
    x_ptr, bias_ptr, out_ptr,
    OC, OH, OW,
    TOTAL,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for base in range(pid0, TOTAL, num_progs):
        n = base // (OH * OW)
        rem = base % (OH * OW)
        oh = rem // OW
        ow = rem % OW
        oc_off = tl.arange(0, BLOCK)
        oc_mask = oc_off < OC
        x_val = tl.load(
            x_ptr + ((n * OC + oc_off) * OH + oh) * OW + ow,
            mask=oc_mask, other=0.0,
        )
        if HAS_BIAS:
            b_val = tl.load(bias_ptr + oc_off, mask=oc_mask, other=0.0)
            res = x_val * b_val
        else:
            res = x_val
        tl.store(
            out_ptr + ((n * OC + oc_off) * OH + oh) * OW + ow,
            res,
            mask=oc_mask,
        )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(kernel_size)
        if isinstance(stride, int):
            self.stride = (stride, stride)
        else:
            self.stride = tuple(stride)
        self.padding = tuple(padding)
        self.dilation = tuple(dilation)
        self.bias_shape = bias_shape
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bool(bias_shape),
        )
        if bias_shape is not None:
            self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        conv_out = self.conv(x)
        n, oc, oh, ow = conv_out.shape
        out = torch.empty_like(conv_out)
        has_bias = hasattr(self, "bias")
        bias = self.bias if has_bias else conv_out
        total = n * oh * ow
        grid = (256,)
        _multiply_kernel[grid](
            conv_out, bias, out,
            oc, oh, ow,
            total,
            HAS_BIAS=has_bias,
            BLOCK=64,
        )
        return out
