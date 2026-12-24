import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel_v4(x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
                               batch_size, in_channels, out_channels, width, kernel_size,
                               TILE_B: tl.constexpr, TILE_O: tl.constexpr):
    # Grid: (cdiv(out_width, 1),) -- one program per output position n
    # Each program computes out[:, :, n] for all batch and output channels
    # Actually let's do: Grid: (out_width,) and each program handles one n position
    # for all (batch, out_channel) pairs
    n = tl.program_id(0)
    out_width = width - kernel_size + 1

    # For this output position n, compute all (b, o) pairs
    # out[b, o, n] = sum_{ic, k} weight[o, ic, k] * softplus(x[b, ic, n+k]) + conv_bias[o] + bias[o]
    #
    # Let's vectorize over batch and out_channels
    # Load all x values for this n: x[:, :, n:n+kernel_size] -> (batch, in_channels, kernel_size)
    # That's batch * in_channels * kernel_size = 128 * 3 * 3 = 1152 values

    # Process in tiles of (TILE_B, TILE_O)
    for b_start in range(0, batch_size, TILE_B):
        b_idx = b_start + tl.arange(0, TILE_B)
        b_mask = b_idx < batch_size
        for o_start in range(0, out_channels, TILE_O):
            o_idx = o_start + tl.arange(0, TILE_O)
            o_mask = o_idx < out_channels

            # acc shape: (TILE_B, TILE_O)
            acc = tl.zeros((TILE_B, TILE_O), dtype=tl.float32)
            for ic in range(in_channels):
                for k in range(kernel_size):
                    # Load x[b_idx, ic, n + k]: shape (TILE_B,)
                    x_offset = b_idx * in_channels * width + ic * width + (n + k)
                    x_vals = tl.load(x_ptr + x_offset, mask=b_mask, other=0.0)  # (TILE_B,)
                    sp = tl.log(1.0 + tl.exp(x_vals))
                    sp = tl.where(x_vals > 20.0, x_vals, sp)
                    # Load weight[o_idx, ic, k]: shape (TILE_O,)
                    w_offset = o_idx * in_channels * kernel_size + ic * kernel_size + k
                    w_vals = tl.load(weight_ptr + w_offset, mask=o_mask, other=0.0)  # (TILE_O,)
                    # acc += sp[:, None] * w_vals[None, :]
                    acc += tl.reshape(sp, (TILE_B, 1)) * tl.reshape(w_vals, (1, TILE_O))

            # Load conv_bias[o_idx]: shape (TILE_O,)
            cb = tl.load(conv_bias_ptr + o_idx, mask=o_mask, other=0.0)
            # Load bias[o_idx]: shape (TILE_O,)
            bb = tl.load(bias_ptr + o_idx, mask=o_mask, other=0.0)
            result = acc + tl.reshape(cb, (1, TILE_O)) + tl.reshape(bb, (1, TILE_O))

            # Store to out[b_idx, o_idx, n]
            out_offset = b_idx[:, None] * out_channels * out_width + o_idx[None, :] * out_width + n
            tl.store(out_ptr + out_offset, result, mask=b_mask[:, None] & o_mask[None, :])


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

        grid = (out_width,)
        _softplus_conv1d_kernel_v4[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            batch_size, self.in_channels, self.out_channels, width, self.kernel_size,
            TILE_B=16, TILE_O=8,
        )
        return out
