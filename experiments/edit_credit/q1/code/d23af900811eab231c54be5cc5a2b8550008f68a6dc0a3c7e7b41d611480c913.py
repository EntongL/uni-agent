import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(
    x_ptr, out_ptr,
    H, W,
    Hm1, Wm1,
):
    pid = tl.program_id(0)
    row = pid // W
    col = pid % W

    # grid_x (linspace over W) is indexed by last axis j -> use col
    # grid_y (linspace over H) is indexed by first axis i -> use row
    fx = -1.0 + 2.0 * (col.to(tl.float32) / Wm1)
    fy = -1.0 + 2.0 * (row.to(tl.float32) / Hm1)
    scale = fx * fy

    base = ((row * W) + col).to(tl.int64)
    x = tl.load(x_ptr + base).to(tl.float32)
    res = x * scale
    tl.store(out_ptr + base, res.to(x_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        x = x.contiguous()
        H, W = self.grid_shape
        out = torch.empty_like(x)
        numel = H * W
        Hm1 = H - 1 if H > 1 else 1
        Wm1 = W - 1 if W > 1 else 1
        grid = (numel,)
        _meshgrid_linspace_kernel[grid](
            x, out, H, W, Hm1, Wm1
        )
        return out
