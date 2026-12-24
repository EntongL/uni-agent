import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(x_ptr, y_ptr, out_ptr, N, C, H, W):
    # Each program handles one (n, c) slice of the HxW plane.
    n = tl.program_id(0)
    c = tl.program_id(1)
    # base offset for this (n, c) slice: n * C * H * W + c * H * W
    base = n * C * H * W + c * H * W
    # Load the HxW tile for x and y
    h_idx = tl.arange(0, H)
    w_idx = tl.arange(0, W)
    # 2D index into the plane
    offsets = h_idx[:, None] * W + w_idx[None, :]
    x_vals = tl.load(x_ptr + base + offsets)
    y_vals = tl.load(y_ptr + base + offsets)
    # grid_x = arange(H) along dim 2 (h), grid_y = arange(W) along dim 3 (w)
    grid_x = h_idx.to(tl.float32)[:, None]
    grid_y = w_idx.to(tl.float32)[None, :]
    # out = relu(y + grid_y)  (reference: out = x + grid_x; out = y + grid_y; relu)
    result = y_vals + grid_y
    result = tl.maximum(result, 0)
    tl.store(out_ptr + base + offsets, result)


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super(ModelNew, self).__init__()
        self.device = device

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(y)
        grid = (N, C)
        _meshgrid_arange_relu_kernel[grid](
            x, y, out, N, C, H, W,
            num_warps=4,
        )
        return out
