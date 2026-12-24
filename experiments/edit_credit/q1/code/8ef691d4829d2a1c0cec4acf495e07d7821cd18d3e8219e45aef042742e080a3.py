import torch
import triton
import triton.language as tl


@triton.jit
def _pow_add_kernel(base_ptr, out_ptr, exponent, addition_value,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK
    mask = offset < 1
    base = tl.load(base_ptr + offset, mask=mask)
    result = tl.math.exp(exponent * tl.math.log(base))
    result += addition_value
    tl.store(out_ptr + offset, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, base, exponent, addition_value):
        super(ModelNew, self).__init__()
        self.base = torch.nn.Parameter(torch.tensor(base, dtype=torch.float32))
        self.exponent = exponent
        self.addition_value = addition_value

    def forward(self, x):
        out = torch.empty((), dtype=torch.float32, device=self.base.device)
        _pow_add_kernel[(1,)](
            self.base,
            out,
            self.exponent,
            self.addition_value,
            BLOCK=1,
        )
        return out
