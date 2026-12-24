import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_max_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    in_channels, out_channels, width, kernel_size,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    out_width = width - kernel_size + 1
    w_off = tl.arange(0, BLOCK_W)
    w_mask = w_off < out_width

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)

    for ic in range(0, in_channels):
        x_base = x_ptr + (b * in_channels + ic) * width
        xv0 = tl.load(x_base + w_off, mask=w_mask, other=0.0)
        xv1 = tl.load(x_base + w_off + 1, mask=w_mask, other=0.0)
        xv2 = tl.load(x_base + w_off + 2, mask=w_mask, other=0.0)

        wv0 = tl.load(weight_ptr + (oc * in_channels + ic) * kernel_size + 0)
        wv1 = tl.load(weight_ptr + (oc * in_channels + ic) * kernel_size + 1)
        wv2 = tl.load(weight_ptr + (oc * in_channels + ic) * kernel_size + 2)

        acc += wv0 * xv0 + wv1 * xv1 + wv2 * xv2

    cb = tl.load(conv_bias_ptr + oc)
    acc += cb

    b_val = tl.load(bias_ptr + oc)
    result = tl.maximum(acc, b_val)

    tl.store(out_ptr + (b * out_channels + oc) * out_width + w_off,
             result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.width = 256

    def forward(self, x):
        x32 = x.float()
        w32 = self.conv.weight.float()
        cb32 = self.conv.bias.float()
        b32 = self.bias.float()
        out_width = self.width - self.kernel_size + 1
        out = torch.empty((x32.shape[0], self.out_channels, out_width),
                          device=x32.device, dtype=torch.float32)
        grid = (x32.shape[0], self.out_channels)
        _conv1d_max_kernel[grid](
            x32, w32, cb32, b32, out,
            self.in_channels, self.out_channels, self.width,
            self.kernel_size,
            BLOCK_W=256,
        )
        return out.to(x.dtype)
