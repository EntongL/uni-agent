import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_ceil_kernel(x_ptr, out_ptr, n, divide_by, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    r = tl.math.fmod(x, divide_by)
    # torch.remainder: result has the sign of the divisor (positive here)
    r = tl.where(r < 0, r + divide_by, r)
    y = tl.math.ceil(r)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size: int, divide_by: int):
        super().__init__()
        self.input_size = input_size
        self.divide_by = divide_by

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _remainder_ceil_kernel[grid](
            x, out, n, self.divide_by, BLOCK=BLOCK
        )
        return out
