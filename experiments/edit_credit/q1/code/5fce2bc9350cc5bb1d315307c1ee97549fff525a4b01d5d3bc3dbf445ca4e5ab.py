import torch
import triton
import triton.language as tl


@triton.jit
def _max3_kernel(x_ptr, px_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(x_ptr + offsets, mask=mask)
    b = tl.load(px_ptr + offsets, mask=mask)
    c = tl.load(y_ptr + offsets, mask=mask)
    r = tl.maximum(tl.maximum(a, b), c)
    tl.store(out_ptr + offsets, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape_x, shape_y):
        super().__init__()
        self.x = torch.nn.Parameter(torch.randn(shape_x))
        self.y = torch.nn.Parameter(torch.randn(shape_y))

    def forward(self, x, y):
        x = x.contiguous()
        px = self.x.contiguous()
        yc = y.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _max3_kernel[grid](x, px, yc, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
