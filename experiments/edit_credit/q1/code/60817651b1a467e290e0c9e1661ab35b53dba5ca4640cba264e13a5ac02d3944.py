import torch
import triton
import triton.language as tl


@triton.jit
def _pow_add_kernel(base_ptr, out_ptr, exponent, addition_value):
    base = tl.load(base_ptr)
    result = tl.exp(exponent * tl.log(base))
    result = result + addition_value
    tl.store(out_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self, base, exponent, addition_value):
        super(ModelNew, self).__init__()
        self.base = torch.nn.Parameter(torch.tensor(base, dtype=torch.float32))
        self.exponent = exponent
        self.addition_value = addition_value

    def forward(self, x):
        base = self.base
        out = torch.empty((), dtype=torch.float32, device=base.device)
        _pow_add_kernel[(1,)](
            base,
            out,
            float(self.exponent),
            float(self.addition_value),
        )
        return out
