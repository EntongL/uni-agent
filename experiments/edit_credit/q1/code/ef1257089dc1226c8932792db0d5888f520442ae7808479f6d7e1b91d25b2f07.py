import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(x_ptr, y_ptr, out_ptr, N, C, H, W,
                                 BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # Each program handles one (n, c) slice of the HxW plane.
    n = tl.program_id(0)
    c = tl.program_id(1)

    h_off = tl.arange(0, BLOCK_H)
    w_off = tl.arange(0, BLOCK_W)
    h_mask = h_off < H
    w_mask = w_off < W

    # base offset for this (n, c) plane
    base = (n * C + c) * H * W

    # load x and y tiles
    x_tile = tl.load(x_ptr + base + h_off[:, None] * W + w_off[None, :],
                     mask=h_mask[:, None] & w_mask[None, :], other=0.0)
    y_tile = tl.load(y_ptr + base + h_off[:, None] * W + w_off[None, :],
                     mask=h_mask[:, None] & w_mask[None, :], other=0.0)

    # grid coordinates: grid_x = h index, grid_y = w index
    grid_x = h_off[:, None].to(tl.float32)
    grid_y = w_off[None, :].to(tl.float32)

    # out = relu(y + grid_y)  (reference: out = x + grid_x; out = y + grid_y; relu)
    result = y_tile + grid_y
    result = tl.maximum(result, 0.0)

    tl.store(out_ptr + base + h_off[:, None] * W + w_off[None, :], result,
             mask=h_mask[:, None] & w_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super(ModelNew, self).__init__()
        self.device = device

    def forward(self, x, y):
        out = torch.empty_like(y)
        N, C, H, W = x.shape
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (N, C)
        _meshgrid_arange_relu_kernel[grid](
            x, y, out, N, C, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
