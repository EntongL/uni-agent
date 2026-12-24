import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, out_ptr, dividend, divisor, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    d = dividend.to(tl.float32)
    r = x - tl.math.floor(x / d) * d
    result = tl.where(r >= divisor, 1, 0).to(x.dtype)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _fmod_ge_kernel[grid](
            x, out, self.dividend, self.divisor, n_elements,
            BLOCK=BLOCK,
        )
        return out
