import torch
import triton
import triton.language as tl


@triton.jit
def _pow_kernel(base_ptr, out_ptr, exponent, addition_value):
    base = tl.load(base_ptr)
    result = tl.exp(exponent * tl.log(base))
    result += addition_value
    tl.store(out_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self, base, exponent, addition_value):
        super(ModelNew, self).__init__()
        self.base = torch.nn.Parameter(torch.tensor(base))
        self.exponent = exponent
        self.addition_value = addition_value

    def forward(self, x):
        out = torch.empty((), device=self.base.device, dtype=self.base.dtype)
        _pow_kernel[(1,)](
            self.base,
            out,
            self.exponent,
            self.addition_value,
        )
        return out
