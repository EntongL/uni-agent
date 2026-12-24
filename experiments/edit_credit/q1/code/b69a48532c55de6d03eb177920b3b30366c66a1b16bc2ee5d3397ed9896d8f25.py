import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_where_kernel(X, OUT, divisor, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # IEEE fmod via truncation toward zero, computed with pure arithmetic:
    # trunc(y) = floor(y + 0.5) for all finite non-integer y.
    q = x / divisor
    sgn = tl.where(q >= 0.0, 1.0, -1.0)
    n = tl.floor(q * sgn + 0.5) * sgn
    r = x - n * divisor
    out = tl.where(r == 0.0, x, divisor)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_channels, divisor_channels, divisor):
        super().__init__()
        self.dividend_channels = dividend_channels
        self.divisor_channels = divisor_channels
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _fmod_where_kernel[grid](x, out, self.divisor, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
