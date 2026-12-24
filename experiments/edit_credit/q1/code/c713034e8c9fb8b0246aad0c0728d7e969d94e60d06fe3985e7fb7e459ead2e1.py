import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_avgpool_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr,
    out_ptr,
    N, C, H, W, OH, OW,
    kernel_size, stride,
    eps,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)

    # Load channel statistics (running mean/var) for this channel
    running_mean = tl.load(running_mean_ptr + c)
    running_var = tl.load(running_var_ptr + c)
    weight = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)

    # Normalize: (x - running_mean) / sqrt(running_var + eps) * weight + bias
    inv_std = 1.0 / tl.sqrt(running_var + eps)

    # Output spatial dimensions
    # For each output position (oh, ow), the pool window covers
    # [oh*stride, oh*stride + kernel_size) x [ow*stride, ow*stride + kernel_size)
    for oh in range(0, OH):
        for ow in range(0, OW):
            # Load the kernel_size x kernel_size window
            # kernel_size is small (3), so we can load it directly
            h_start = oh * stride
            w_start = ow * stride

            # Load the window: kernel_size x kernel_size
            h_offsets = tl.arange(0, 4)  # power of 2 >= kernel_size
            w_offsets = tl.arange(0, 4)
            mask_h = h_offsets < kernel_size
            mask_w = w_offsets < kernel_size
            mask = mask_h[:, None] & mask_w[None, :]

            # Input positions for this window
            h_pos = h_start + h_offsets
            w_pos = w_start + w_offsets

            # Bounds check for input
            in_bounds = (h_pos < H) & (w_pos < W)
            mask = mask & in_bounds[:, None] & in_bounds[None, :]

            # Load from input: x[n, c, h, w]
            # Layout: N, C, H, W -> offset = n*C*H*W + c*H*W + h*W + w
            base = n * C * H * W + c * H * W
            window = tl.load(
                x_ptr + base + h_pos[:, None] * W + w_pos[None, :],
                mask=mask,
                other=0.0,
            )

            # Apply batch norm
            normalized = (window - running_mean) * inv_std * weight + bias

            # Average pool: sum / kernel_size^2
            pool_result = tl.sum(normalized) / (kernel_size * kernel_size)

            # Store to output: out[n, c, oh, ow]
            out_offset = n * C * OH * OW + c * OH * OW + oh * OW + ow
            tl.store(out_ptr + out_offset, pool_result)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_units, kernel_size, stride):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(in_channels)
        self.avg_pool = nn.AvgPool2d(kernel_size=kernel_size, stride=stride)
        self.num_units = num_units
        self.kernel_size = kernel_size
        self.stride = stride
        self.in_channels = in_channels

    def forward(self, x):
        N, C, H, W = x.shape
        OH = (H - self.kernel_size) // self.stride + 1
        OW = (W - self.kernel_size) // self.stride + 1

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        grid = (N, C)
        _bn_avgpool_kernel[grid](
            x,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            out,
            N, C, H, W, OH, OW,
            self.kernel_size, self.stride,
            self.batch_norm.eps,
            BLOCK_H=4,
            BLOCK_W=4,
        )
        return out
