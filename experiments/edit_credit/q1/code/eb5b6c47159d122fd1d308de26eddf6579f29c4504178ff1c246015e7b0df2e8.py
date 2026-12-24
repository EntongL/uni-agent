import torch
import triton
import triton.language as tl


@triton.jit
def _pow_add_kernel(base_ptr, out_ptr, numel, exponent, addition_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    b = tl.load(base_ptr + offs, mask=mask)
    result = tl.math.exp(exponent * tl.math.log(b))
    result = result + addition_value
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, base, exponent, addition_value):
        super(ModelNew, self).__init__()
        self.base = torch.nn.Parameter(torch.tensor(base, dtype=torch.float32))
        self.exponent = float(exponent)
        self.addition_value = float(addition_value)

    def forward(self, x):
        result = torch.empty_like(self.base)
        numel = self.base.numel()
        BLOCK = 1024
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _pow_add_kernel[grid](
            self.base,
            result,
            numel,
            self.exponent,
            self.addition_value,
            BLOCK=BLOCK,
        )
        return result
