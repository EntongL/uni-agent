import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_kernel(x_ptr, y_ptr, n, divisor, BLOCK: tl.constexpr):
    for start in range(0, n, BLOCK * tl.num_programs(0)):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        q = tl.floor(x / divisor)
        y = x - q * divisor
        tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def _cumsum_kernel(y_ptr, out_ptr, n, offset, BLOCK: tl.constexpr):
    for start in range(0, n, BLOCK * tl.num_programs(0)):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        result = tl.cumsum(y, axis=0) + offset
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, offset):
        super().__init__()
        self.divisor = divisor
        self.offset = offset

    def forward(self, x):
        n = x.numel()
        BLOCK = 1024
        y = torch.empty_like(x)
        out = torch.empty_like(x)
        grid = (256,)
        _fmod_kernel[grid](x, y, n, self.divisor, BLOCK=BLOCK)
        _cumsum_kernel[grid](y, out, n, self.offset, BLOCK=BLOCK)
        return out
