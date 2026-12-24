import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, out_ptr, n_elements,
                     dividend, divisor,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # torch.fmod(x, dividend): result has sign of dividend (here positive),
    # magnitude |x| - |x|/|d| * |d|.
    ax = tl.abs(x)
    ad = tl.abs(dividend)
    q = tl.floor(ax / ad)
    r = ax - q * ad
    # torch.ge(r, divisor)
    res = r >= divisor
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        if n == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](x, out, n, self.dividend, self.divisor,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out
