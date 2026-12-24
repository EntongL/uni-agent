import torch
import triton
import triton.language as tl


@triton.jit
def _floor_sinc_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_off < n_elements
    x = tl.load(X + block_off, mask=mask)
    fx = tl.floor(x)
    pixfx = fx * 3.141592653589793
    # sinc(fx) = sin(pi*fx)/(pi*fx), with sinc(0)=1
    num = tl.sin(pixfx)
    fx_is_zero = fx == 0
    fx_safe = tl.where(fx_is_zero, 1.0, pixfx)
    val = tl.where(fx_is_zero, 1.0, num / fx_safe)
    tl.store(Y + block_off, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 512
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _floor_sinc_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
