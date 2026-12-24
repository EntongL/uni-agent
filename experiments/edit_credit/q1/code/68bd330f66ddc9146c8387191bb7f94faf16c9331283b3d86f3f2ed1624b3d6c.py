import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, out_ptr, n_elements, dividend, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    q = tl.floor(x / dividend)
    r = x - q * dividend
    # ge(r, divisor) as a boolean: 0 when r < divisor, >0 when r >= divisor
    diff = tl.maximum(tl.zeros_like(r), r - divisor)
    res = tl.minimum(tl.full([BLOCK], 1.0, dtype=r.dtype), diff)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = triton.next_power_of_2(n_elements)
        if BLOCK < 16:
            BLOCK = 16
        grid = (1,)
        _fmod_ge_kernel[grid](x, out, n_elements, self.dividend, self.divisor, BLOCK=BLOCK)
        return out
