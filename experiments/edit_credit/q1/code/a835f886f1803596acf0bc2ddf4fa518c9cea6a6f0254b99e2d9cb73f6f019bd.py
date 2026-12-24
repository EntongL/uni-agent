import torch
import triton
import triton.language as tl


@triton.jit
def _triple_max_kernel(XP, YP, SP, OP, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(XP + offsets, mask=mask)
    y = tl.load(YP + offsets, mask=mask)
    s = tl.load(SP + offsets, mask=mask)
    res = tl.maximum(tl.maximum(x, s), y)
    tl.store(OP + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape_x, shape_y):
        super().__init__()
        self.x = torch.nn.Parameter(torch.randn(shape_x))

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(max(1, n_elements))
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _triple_max_kernel[grid](x, y, self.x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
