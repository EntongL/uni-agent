import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(y_ptr, out_ptr,
                                 H, W,
                                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = H * W
    mask = offs < total

    h = offs // W
    w = offs % W

    y_val = tl.load(y_ptr + offs, mask=mask)
    # reference: out = relu(y + grid_y) where grid_y is the column index (w)
    res = y_val + w.to(y_val.dtype)
    res = tl.maximum(res, tl.zeros((), dtype=res.dtype))
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, x, y):
        B, C, H, W = y.shape
        out = torch.empty_like(y)
        total = H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _meshgrid_arange_relu_kernel[grid](y, out, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
