import torch
import triton
import triton.language as tl


@triton.jit
def _abs_deg2rad_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    x = tl.abs(x)
    # deg2rad: multiply by pi / 180
    y = x * (3.141592653589793 / 180.0)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _abs_deg2rad_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
