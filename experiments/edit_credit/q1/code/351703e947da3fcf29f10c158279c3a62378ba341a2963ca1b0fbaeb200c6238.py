import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_min_remainder_kernel(x_ptr, out_ptr, n, min_val, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.maximum(x, min_val)
    # torch.remainder: result has the sign of the divisor (positive here)
    r = x - tl.floor(x / divisor) * divisor
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_val, divisor):
        super().__init__()
        self.min_val = min_val
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _clamp_min_remainder_kernel[grid](
            x, out, n, self.min_val, self.divisor, BLOCK=BLOCK
        )
        return out
