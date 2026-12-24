import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, out_ptr, dividend, divisor, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    fmod = x - tl.floor(x / dividend) * dividend
    res = fmod >= divisor
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK = 256
        grid = (triton.cdiv(N, BLOCK),)
        _fmod_ge_kernel[grid](
            x, out, float(self.dividend), float(self.divisor), N,
            BLOCK=BLOCK,
        )
        return out
