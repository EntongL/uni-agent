import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_log_kernel(x_ptr, out_ptr, n, divisor, base, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    d = tl.full([1], divisor, dtype=x.dtype)
    b = tl.full([1], base, dtype=x.dtype)
    y = x - d * tl.floor(x / d)
    y = tl.log(y + b)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, base):
        super().__init__()
        self.divisor = divisor
        self.base = base

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _fmod_log_kernel[grid](
            x, out, n, self.divisor, self.base, BLOCK=BLOCK
        )
        return out
