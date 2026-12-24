import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(X, Out, n_elements,
                     dividend, divisor,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    r = x - dividend * tl.floor(x / dividend)
    res = r >= divisor
    tl.store(Out + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        if n_elements == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](
            x, out, n_elements,
            self.dividend, self.divisor,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
