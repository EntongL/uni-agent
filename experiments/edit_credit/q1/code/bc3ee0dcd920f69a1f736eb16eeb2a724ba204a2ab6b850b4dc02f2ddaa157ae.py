import torch
import triton
import triton.language as tl


@triton.jit
def _pow_add_kernel(base_ptr, out_ptr, exponent, addition_value, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK
    mask = offset + tl.arange(0, BLOCK) < n
    base = tl.load(base_ptr + offset, mask=mask, other=0.0)
    result = tl.exp(exponent * tl.log(base))
    result = result + addition_value
    tl.store(out_ptr + offset, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, base, exponent, addition_value):
        super(ModelNew, self).__init__()
        self.base = torch.nn.Parameter(torch.tensor(base, dtype=torch.float32))
        self.exponent = exponent
        self.addition_value = addition_value

    def forward(self, x):
        base = self.base
        out = torch.empty_like(base, dtype=torch.float32)
        n = out.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _pow_add_kernel[grid](
            base,
            out,
            float(self.exponent),
            float(self.addition_value),
            n,
            BLOCK=BLOCK,
        )
        return out
