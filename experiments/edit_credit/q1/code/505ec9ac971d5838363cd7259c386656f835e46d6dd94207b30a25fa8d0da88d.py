import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, out_ptr, dividend, divisor, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    # fmod(a, b) = a - b * trunc(a / b)
    q = tl.math.trunc(x / dividend)
    y = x - q * dividend
    res = tl.ge(y, divisor)
    tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        numel = x.numel()
        BLOCK = max(1, (numel + 255) // 256)
        grid = (1,)
        _fmod_ge_kernel[grid](x, out, self.dividend, self.divisor, numel, BLOCK=BLOCK)
        return out
