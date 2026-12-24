import torch
import triton
import triton.language as tl


@triton.jit
def _triple_max_kernel(x_ptr, selfx_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    sx = tl.load(selfx_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    res = tl.maximum(tl.maximum(x, sx), y)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape_x, shape_y):
        super().__init__()
        self.x = torch.nn.Parameter(torch.randn(shape_x))
        self.y = torch.nn.Parameter(torch.randn(shape_y))

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        sx = self.x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _triple_max_kernel[grid](x, sx, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
