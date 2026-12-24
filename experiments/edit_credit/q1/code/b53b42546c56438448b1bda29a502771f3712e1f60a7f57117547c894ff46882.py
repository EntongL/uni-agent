import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
                            in_channels, out_channels, width, kernel_size):
    o = tl.program_id(0)
    # out width = width - kernel_size + 1
    out_width = width - kernel_size + 1
    # For each output position n in [0, out_width)
    # out[o, n] = sum_{ic, k} weight[o, ic, k] * softplus(x[:, ic, n + k]) + conv_bias[o] + bias[o]
    # Process all output positions for this output channel
    # x is (batch, in_channels, width)
    # We loop over output positions in tiles
    TILE_N = 32
    for n_start in range(0, out_width, TILE_N):
        n_idx = n_start + tl.arange(0, TILE_N)
        n_mask = n_idx < out_width
        # Accumulate over in_channels and kernel_size
        acc = tl.zeros((TILE_N,), dtype=tl.float32)
        for ic in range(in_channels):
            for k in range(kernel_size):
                # x[:, ic, n_idx + k] -> shape (batch, TILE_N)
                # We need to sum over batch? No, conv1d operates per batch element.
                # Actually conv1d: input (N, C_in, L), weight (C_out, C_in, K), output (N, C_out, L-K+1)
                # So for each batch element b:
                # out[b, o, n] = sum_{ic, k} weight[o, ic, k] * x[b, ic, n+k]
                # We need to handle batch dimension. Let's process one batch element at a time
                # or vectorize over batch.
                pass
        # This approach is getting complex. Let me restructure.
        break


@triton.jit
def _softplus_conv1d_kernel_v2(x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
                               batch_size, in_channels, out_channels, width, kernel_size):
    # Grid: (batch_size * out_channels,)
    # Each program handles one (batch, out_channel) pair
    pid = tl.program_id(0)
    b = pid // out_channels
    o = pid % out_channels

    out_width = width - kernel_size + 1

    # Load weight for this output channel: weight[o, ic, k] for ic in [0, in_channels), k in [0, kernel_size)
    # weight shape: (out_channels, in_channels, kernel_size)
    # Load conv_bias[o]
    cb = tl.load(conv_bias_ptr + o)
    # Load bias[o]
    bb = tl.load(bias_ptr + o)

    # Process output positions in tiles
    TILE_N = 64
    for n_start in range(0, out_width, TILE_N):
        n_idx = n_start + tl.arange(0, TILE_N)
        n_mask = n_idx < out_width

        acc = tl.zeros((TILE_N,), dtype=tl.float32)
        for ic in range(in_channels):
            for k in range(kernel_size):
                # Load x[b, ic, n_idx + k]: shape (TILE_N,)
                # x layout: (batch, in_channels, width), stride: (in_channels*width, width, 1)
                x_offset = b * in_channels * width + ic * width + (n_idx + k)
                x_vals = tl.load(x_ptr + x_offset, mask=n_mask, other=0.0)
                # softplus: log(1 + exp(x))
                sp = tl.log(1.0 + tl.exp(x_vals))
                # Load weight[o, ic, k]
                w = tl.load(weight_ptr + o * in_channels * kernel_size + ic * kernel_size + k)
                acc += w * sp

        # Add biases
        result = acc + cb + bb
        # Store to out[b, o, n_idx]
        # out layout: (batch, out_channels, out_width), stride: (out_channels*out_width, out_width, 1)
        out_offset = b * out_channels * out_width + o * out_width + n_idx
        tl.store(out_ptr + out_offset, result, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size = x.shape[0]
        width = x.shape[2]
        out_width = width - self.kernel_size + 1
        out = torch.empty((batch_size, self.out_channels, out_width), device=x.device, dtype=x.dtype)

        grid = (batch_size * self.out_channels,)
        _softplus_conv1d_kernel_v2[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            batch_size, self.in_channels, self.out_channels, width, self.kernel_size,
        )
        return out
