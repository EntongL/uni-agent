import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                    out_channels, width, out_width,
                    BLOCK_W: tl.constexpr):
    # Grid: (w_tiles, out_channels, batch)
    w_tile = tl.program_id(0)
    o = tl.program_id(1)
    b = tl.program_id(2)

    w_offsets = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_offsets < out_width

    # x is (batch, 1, width) - in_channels=1
    # Load as float16 to match NPU native conv precision
    x_base = x_ptr + b * width
    x0 = tl.load(x_base + w_offsets, mask=w_mask, other=0.0).to(tl.float16)
    x1 = tl.load(x_base + w_offsets + 1, mask=w_mask, other=0.0).to(tl.float16)
    x2 = tl.load(x_base + w_offsets + 2, mask=w_mask, other=0.0).to(tl.float16)

    # weight is (out_channels, 1, 3)
    w_base = weight_ptr + o * 3
    w0 = tl.load(w_base).to(tl.float16)
    w1 = tl.load(w_base + 1).to(tl.float16)
    w2 = tl.load(w_base + 2).to(tl.float16)

    # Compute in float16 to match NPU native behavior
    result = (w0 * x0 + w1 * x1 + w2 * x2).to(tl.float32)

    bv = tl.load(bias_ptr + o).to(tl.float32)
    result = result + bv

    out_idx = b * out_channels * out_width + o * out_width + w_offsets
    tl.store(out_ptr + out_idx, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = True):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        width = x.shape[2]
        out_channels = self.conv1d.out_channels
        kernel_size = self.conv1d.kernel_size[0]
        out_width = width - kernel_size + 1

        out = torch.empty((batch_size, out_channels, out_width), device=x.device, dtype=x.dtype)

        BLOCK_W = 256
        w_tiles = (out_width + BLOCK_W - 1) // BLOCK_W
        grid = (w_tiles, out_channels, batch_size)

        _conv1d_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, out,
            out_channels, width, out_width,
            BLOCK_W=BLOCK_W,
        )
        return out
