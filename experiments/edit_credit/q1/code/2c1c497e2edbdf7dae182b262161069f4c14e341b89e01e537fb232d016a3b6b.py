import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_softplus_conv1d_bias_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, out_bias_ptr, out_ptr,
    in_channels, out_channels, width, kernel_size, batch_size,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    out_width = width - kernel_size + 1
    w_offs = tl.arange(0, BLOCK_W)
    w_mask = w_offs < out_width

    for oc in range(out_channels):
        # conv_bias[oc] and out_bias[oc] are scalar pointer loads
        cb = tl.load(conv_bias_ptr + oc)
        ob = tl.load(out_bias_ptr + oc)

        # Accumulate over input channels and kernel positions
        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for ic in range(in_channels):
            for k in range(kernel_size):
                w = tl.load(weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k)
                xv = tl.load(x_ptr + b * in_channels * width + ic * width + w_offs + k, mask=w_mask, other=0.0)
                sp = tl.log(1.0 + tl.exp(xv))
                acc += w * sp

        result = acc + cb + ob
        tl.store(
            out_ptr + b * out_channels * out_width + oc * out_width + w_offs,
            result,
            mask=w_mask,
        )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        kernel_size = self.conv1d.kernel_size[0]
        out_width = width - kernel_size + 1

        out = torch.empty(batch_size, self.conv1d.out_channels, out_width, device=x.device, dtype=x.dtype)
        BLOCK_W = 256
        grid = (batch_size,)
        _fused_softplus_conv1d_bias_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            in_channels, self.conv1d.out_channels, width, kernel_size, batch_size,
            BLOCK_W=BLOCK_W,
        )
        return out
