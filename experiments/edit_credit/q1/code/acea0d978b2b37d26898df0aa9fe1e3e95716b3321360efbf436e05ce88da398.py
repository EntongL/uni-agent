import torch
import triton
import triton.language as tl


@triton.jit
def _div_remainder_kernel(x_ptr, out_ptr, denominator, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    denom = tl.full([1], denominator, dtype=tl.float32)
    q = tl.math.div_rn(x, denom)
    result = tl.math.fmod(q, 2.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, denominator):
        super(ModelNew, self).__init__()
        self.denominator = denominator

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _div_remainder_kernel[grid](
            x, out, self.denominator, n_elements, BLOCK=BLOCK
        )
        return out
