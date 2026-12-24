import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, out_ptr, dividend, divisor, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    q = tl.floor(x / dividend)
    r = x - q * dividend
    res = tl.ge(r, divisor)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = float(dividend)
        self.divisor = float(divisor)

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        x = x.contiguous()
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](x, out, self.dividend, self.divisor, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
