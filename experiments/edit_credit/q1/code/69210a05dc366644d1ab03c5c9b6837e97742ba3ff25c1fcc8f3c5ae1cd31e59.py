import torch
import triton
import triton.language as tl


@triton.jit
def _max3_kernel(x_ptr, sx_ptr, y_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    a = tl.load(x_ptr + offsets, mask=mask)
    b = tl.load(sx_ptr + offsets, mask=mask)
    c = tl.load(y_ptr + offsets, mask=mask)
    r = tl.maximum(tl.maximum(a, b), c)
    tl.store(out_ptr + offsets, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape_x, shape_y):
        super().__init__()
        self.x = torch.nn.Parameter(torch.randn(shape_x))

    def forward(self, x, y):
        N = x.numel()
        out = torch.empty_like(x)
        xflat = x.contiguous()
        yflat = y.contiguous()
        sxflat = self.x.contiguous()
        BLOCK_SIZE = 64
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _max3_kernel[grid](xflat, sxflat, yflat, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
