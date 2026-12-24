import torch
import triton
import triton.language as tl


@triton.jit
def _scale_kernel(x_ptr, out_ptr, H, W):
    pid = tl.program_id(0)
    row = pid // W
    col = pid % W
    # linspace(-1, 1, N) value at index i: -1 + 2*i/(N-1)
    gx = -1.0 + 2.0 * (col / (W - 1))
    gy = -1.0 + 2.0 * (row / (H - 1))
    # x is (1, 3, H, W); channel c at offset c*H*W
    c = tl.program_id(1)
    base = c * H * W
    val = tl.load(x_ptr + base + row * W + col)
    tl.store(out_ptr + base + row * W + col, val * gx * gy)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        x = x.contiguous()
        H, W = self.grid_shape
        out = torch.empty_like(x)
        _scale_kernel[(H * W, x.shape[1])](x, out, H, W)
        return out
