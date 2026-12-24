import torch
import triton
import triton.language as tl


@triton.jit
def _pow_add_kernel(base_ptr, out_ptr, exponent, addition_value,
                    BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    base = tl.load(base_ptr + offs)
    result = tl.exp(exponent * tl.log(base))
    result = result + addition_value
    tl.store(out_ptr + offs, result)


class ModelNew(torch.nn.Module):
    def __init__(self, base, exponent, addition_value):
        super(ModelNew, self).__init__()
        self.base = torch.nn.Parameter(torch.tensor(base, dtype=torch.float32))
        self.exponent = exponent
        self.addition_value = addition_value

    def forward(self, x):
        x = x.float()
        base = self.base.to(x.dtype)
        out = torch.empty_like(x)
        numel = out.numel()
        BLOCK = 256
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _pow_add_kernel[grid](
            base, out,
            self.exponent,
            self.addition_value,
            BLOCK=BLOCK,
        )
        return out
