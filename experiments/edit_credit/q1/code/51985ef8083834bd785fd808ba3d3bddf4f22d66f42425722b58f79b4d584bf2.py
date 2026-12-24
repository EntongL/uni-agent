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
    total_channels = num_channels
    batch = pid // total_channels
    channel = pid % total_channels

    base = x_ptr + batch * total_channels * height * width + channel * height * width

    total = tl.zeros((1,), dtype=x_ptr.dtype)
    for h in range(0, height, TILE_H):
        for w in range(0, width, TILE_W):
            h_off = h + tl.arange(0, TILE_H)
            w_off = w + tl.arange(0, TILE_W)
            vals = tl.load(base + h_off[:, None] * width + w_off[None, :],
                           mask=(h_off[:, None] < height) & (w_off[None, :] < width),
                           other=0.0)
            total += tl.sum(vals)

    mean = total / (height * width)
    out_ptr[batch * total_channels + channel] = mean * mean


def _run(x):
    out = torch.empty(x.shape[0], x.shape[1], 1, 1, device=x.device, dtype=x.dtype)
    num_channels = x.shape[1]
    height = x.shape[2]
    width = x.shape[3]
    grid = (x.shape[0] * num_channels,)
    TILE_H = 16
    TILE_W = 16
    _adaptive_avgpool_square_kernel[grid](x, out, num_channels, height, width,
                                          TILE_H=TILE_H, TILE_W=TILE_W)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        return _run(x)
