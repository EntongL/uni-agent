import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(
    y_ptr,
    out_ptr,
    N, C, H, W,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one contiguous tile of the flattened H*W plane.
    # grid_y[i, j] = j, and the result is relu(y + grid_y).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = H * W
    mask = offs < total
    col = offs % W
    base = offs
    y_val = tl.load(y_ptr + base, mask=mask)
    res = y_val + col.to(y_val.dtype)
    res = tl.maximum(res, 0.0)
    tl.store(out_ptr + base, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super(ModelNew, self).__init__()
        self.device = device

    def forward(self, x, y):
        out = torch.empty_like(y)
        N, C, H, W = y.shape
        total = H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _meshgrid_arange_relu_kernel[grid](
            y, out, N, C, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
