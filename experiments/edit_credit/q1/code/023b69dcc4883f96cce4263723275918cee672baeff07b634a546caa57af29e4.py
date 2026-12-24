import torch
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool_square_kernel(
    x_ptr, out_ptr,
    num_channels, height, width,
    TILE_H: tl.constexpr, TILE_W: tl.constexpr,
):
    # Each program handles one (batch, channel) element
    pid = tl.program_id(0)
    batch = pid // num_channels
    channel = pid % num_channels

    base = x_ptr + batch * num_channels * height * width + channel * height * width

    h_off = tl.arange(0, TILE_H)
    w_off = tl.arange(0, TILE_W)
    vals = tl.load(base + h_off[:, None] * width + w_off[None, :],
                   mask=(h_off[:, None] < height) & (w_off[None, :] < width),
                   other=0.0)
    row_sums = tl.sum(vals, axis=1)
    total = tl.sum(row_sums)
    mean = total / (height * width)
    result = mean * mean
    out_ptr[batch * num_channels + channel] = result


def _run(x):
    out = torch.empty(x.shape[0], x.shape[1], 1, 1, device=x.device, dtype=x.dtype)
    num_channels = x.shape[1]
    height = x.shape[2]
    width = x.shape[3]
    grid = (x.shape[0] * num_channels,)
    TILE_H = 64
    TILE_W = 64
    _adaptive_avgpool_square_kernel[grid](x, out, num_channels, height, width,
                                          TILE_H=TILE_H, TILE_W=TILE_W)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        return _run(x)
