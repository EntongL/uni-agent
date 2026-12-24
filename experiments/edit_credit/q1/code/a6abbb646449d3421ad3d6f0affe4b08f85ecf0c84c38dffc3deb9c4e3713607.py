import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maximum_kernel(
    x_ptr, bias_ptr, out_ptr,
    OC, OW,
    BLOCK_OW: tl.constexpr,
):
    n = tl.program_id(0)
    oc = tl.program_id(1)
    for w_start in range(0, OW, BLOCK_OW):
        w_offsets = w_start + tl.arange(0, BLOCK_OW)
        w_mask = w_offsets < OW
        x_val = tl.load(x_ptr + n * OC * OW + oc * OW + w_offsets, mask=w_mask, other=0.0)
        b_val = tl.load(bias_ptr + oc)
        result = tl.maximum(x_val, b_val)
        tl.store(out_ptr + n * OC * OW + oc * OW + w_offsets, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        conv_out = F.conv1d(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        N, OC, OW = conv_out.shape
        out = torch.empty((N, OC, OW), device=x.device, dtype=torch.float32)
        grid = (N, OC)
        _maximum_kernel[grid](
            conv_out, self.bias, out,
            OC, OW,
            BLOCK_OW=256,
        )
        return out
