import torch
import triton
import triton.language as tl


@triton.jit
def _pow_kernel(out_ptr, base, exponent, addition_value):
    idx = tl.program_id(0)
    b = tl.full([1], base, tl.float32)[0]
    result = tl.exp(exponent * tl.log(b))
    result = result + addition_value
    tl.store(out_ptr + idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self, base, exponent, addition_value):
        super(ModelNew, self).__init__()
        self.base = torch.nn.Parameter(torch.tensor(base))
        self.exponent = exponent
        self.addition_value = addition_value

    def forward(self, x):
        base = self.base.item()
        exponent = self.exponent
        addition_value = self.addition_value
        out = torch.empty([1], device=x.device, dtype=torch.float32)
        _pow_kernel[(1,)](out, base, exponent, addition_value)
        return out
