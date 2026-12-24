import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_cumsum_kernel(x_ptr, out_ptr, n, divisor, offset):
    idx = tl.arange(0, 16)
    mask = idx < n
    x = tl.load(x_ptr + idx, mask=mask)
    q = tl.floor(x / divisor)
    y = x - q * divisor
    c = tl.cumsum(y, axis=0) + offset
    tl.store(out_ptr + idx, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, offset):
        super().__init__()
        self.divisor = divisor
        self.offset = offset

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _fmod_cumsum_kernel[(1,)](x, out, n, self.divisor, self.offset)
        return out
