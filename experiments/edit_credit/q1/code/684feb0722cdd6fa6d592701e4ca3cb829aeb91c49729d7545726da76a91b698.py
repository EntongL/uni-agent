import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(X, OUT, n_elements,
                     dividend, divisor,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    r = x - tl.floor(x / dividend) * dividend
    result = r >= divisor
    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](x, out, n_elements,
                              self.dividend, self.divisor,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out
