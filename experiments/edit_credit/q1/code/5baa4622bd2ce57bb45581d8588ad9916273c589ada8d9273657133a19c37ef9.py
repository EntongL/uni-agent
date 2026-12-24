import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_cumsum_kernel(x_ptr, out_ptr, n, divisor, offset, BLOCK: tl.constexpr):
    # single program computes fmod then inclusive cumsum over the whole vector
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.fmod(x, divisor)
    result = tl.cumsum(y, axis=0) + offset
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, offset):
        super().__init__()
        self.divisor = divisor
        self.offset = offset

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        _fmod_cumsum_kernel[(1,)](x, out, n, self.divisor, self.offset, BLOCK=BLOCK)
        return out
