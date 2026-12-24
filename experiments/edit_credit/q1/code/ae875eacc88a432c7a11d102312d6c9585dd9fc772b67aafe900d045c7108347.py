import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(X, Out, n_elements,
                     dividend, divisor,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    q = tl.floor(x / dividend)
    r = x - q * dividend
    out = r >= divisor
    tl.store(Out + offsets, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](
            x, out, n,
            self.dividend, self.divisor,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
