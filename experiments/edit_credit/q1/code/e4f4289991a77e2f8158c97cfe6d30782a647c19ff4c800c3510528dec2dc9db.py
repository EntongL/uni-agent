import torch
import triton
import triton.language as tl


@triton.jit
def _acos_remainder_kernel(x_ptr, out_ptr, n, input_size, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) = atan2(sqrt(1 - x*x), x)
    one_minus = tl.maximum(1.0 - x * x, 0.0)
    a = tl.math.atan2(tl.sqrt(one_minus), x)
    r = tl.math.fmod(a, input_size)
    # torch.remainder: result has sign of divisor (positive here)
    r = tl.where(r < 0, r + input_size, r)
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _acos_remainder_kernel[grid](
            x, out, n, self.input_size, BLOCK=BLOCK
        )
        return out
