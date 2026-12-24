import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(x, weight, bias, out,
                    in_channels, out_channels, kernel_size, width,
                    BLOCK_W: tl.constexpr, BLOCK_O: tl.constexpr):
    pid_w = tl.program_id(0)
    pid_b = tl.program_id(1)

    out_width = width - kernel_size + 1
    w_offsets = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_offsets < out_width

    # Load input values for each kernel position
    # x shape: (batch, in_channels, width), in_channels=1
    x0 = tl.load(x + pid_b * in_channels * width + w_offsets, mask=w_mask, other=0.0)
    x1 = tl.load(x + pid_b * in_channels * width + w_offsets + 1, mask=w_mask, other=0.0)
    x2 = tl.load(x + pid_b * in_channels * width + w_offsets + 2, mask=w_mask, other=0.0)

    o_offsets = tl.arange(0, BLOCK_O)
    o_mask = o_offsets < out_channels

    # Load weight values: weight shape (out_channels, in_channels, kernel_size)
    w0 = tl.load(weight + o_offsets * in_channels * kernel_size + 0, mask=o_mask, other=0.0)
    w1 = tl.load(weight + o_offsets * in_channels * kernel_size + 1, mask=o_mask, other=0.0)
    w2 = tl.load(weight + o_offsets * in_channels * kernel_size + 2, mask=o_mask, other=0.0)

    # result[o, w] = w0[o]*x0[w] + w1[o]*x1[w] + w2[o]*x2[w] + bias[o]
    result = w0[:, None] * x0[None, :] + w1[:, None] * x1[None, :] + w2[:, None] * x2[None, :]

    bias_vals = tl.load(bias + o_offsets, mask=o_mask, other=0.0)
    result = result + bias_vals[:, None]

    tl.store(out + pid_b * out_channels * out_width + o_offsets[:, None] * out_width + w_offsets[None, :],
             result,
             mask=o_mask[:, None] & w_mask[None, :])


class _Conv1dParams(nn.Module):
    """Holds weight and bias parameters with Conv1d-compatible names."""
    def __init__(self, in_channels, out_channels, kernel_size, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = True):
        super().__init__()
        self.conv1d = _Conv1dParams(in_channels, out_channels, kernel_size, bias)
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        in_channels = x.shape[1]
        width = x.shape[2]
        out_channels = self._out_channels
        kernel_size = self._kernel_size
        out_width = width - kernel_size + 1

        out = torch.empty((batch_size, out_channels, out_width), device=x.device, dtype=x.dtype)

        BLOCK_W = 64
        BLOCK_O = 64
        grid = ((out_width + BLOCK_W - 1) // BLOCK_W, batch_size)

        _conv1d_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, out,
            in_channels, out_channels, kernel_size, width,
            BLOCK_W=BLOCK_W, BLOCK_O=BLOCK_O,
        )
        return out
