import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_kernel(
    conv_ptr, out_ptr, numel,
    BLOCK: tl.constexpr,
):
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for base in range(pid0 * BLOCK, numel, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < numel
        conv_val = tl.load(conv_ptr + offs, mask=mask, other=0.0)
        result = tl.abs(conv_val)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.conv_transpose3d = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        conv_out = self.conv_transpose3d(x)
        out = torch.empty_like(conv_out)
        numel = conv_out.numel()
        BLOCK = 4096
        grid = (256,)
        _abs_kernel[grid](
            conv_out, out, numel,
            BLOCK=BLOCK,
        )
        return out
