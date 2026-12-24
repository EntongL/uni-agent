import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, out_ptr, dividend, divisor, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    q = tl.floor(x / dividend)
    r = x - q * dividend
    res = r >= divisor
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](x, out, self.dividend, self.divisor, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
