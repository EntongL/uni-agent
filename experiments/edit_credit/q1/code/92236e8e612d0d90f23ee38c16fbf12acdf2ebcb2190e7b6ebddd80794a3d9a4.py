import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_bias_kernel(x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
                        batch_size, in_channels, out_channels, width, kernel_size,
                        TILE_N: tl.constexpr):
    # x_ptr already contains softplus(x)
    # Grid: (batch_size * out_channels,)
    pid = tl.program_id(0)
    b = pid // out_channels
    o = pid % out_channels

    out_width = width - kernel_size + 1

    # Load conv_bias[o]
    cb = tl.load(conv_bias_ptr + o)
    # Load bias[o]
    bb = tl.load(bias_ptr + o)

    # Process output positions in tiles
    for n_start in range(0, out_width, TILE_N):
        n_idx = n_start + tl.arange(0, TILE_N)
        n_mask = n_idx < out_width

        acc = tl.zeros((TILE_N,), dtype=tl.float32)
        for ic in range(in_channels):
            for k in range(kernel_size):
                # Load x[b, ic, n_idx + k]: shape (TILE_N,)
                x_offset = b * in_channels * width + ic * width + (n_idx + k)
                x_vals = tl.load(x_ptr + x_offset, mask=n_mask, other=0.0)
                # Load weight[o, ic, k]
                w = tl.load(weight_ptr + o * in_channels * kernel_size + ic * kernel_size + k)
                acc += w * x_vals

        # Add biases
        result = acc + cb + bb
        # Store to out[b, o, n_idx]
        out_offset = b * out_channels * out_width + o * out_width + n_idx
        tl.store(out_ptr + out_offset, result, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Compute softplus in PyTorch to match reference exactly
        x_sp = self.softplus(x)
        batch_size = x_sp.shape[0]
        width = x_sp.shape[2]
        out_width = width - self.kernel_size + 1
        out = torch.empty((batch_size, self.out_channels, out_width), device=x_sp.device, dtype=x_sp.dtype)

        grid = (batch_size * self.out_channels,)
        _conv1d_bias_kernel[grid](
            x_sp, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            batch_size, self.in_channels, self.out_channels, width, self.kernel_size,
            TILE_N=64,
        )
        return out
