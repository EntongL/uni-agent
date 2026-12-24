import torch
import triton
import triton.language as tl


@triton.jit
def _pow_add_kernel(base_ptr, out_ptr, exponent, addition_value,
                    BLOCK: tl.constexpr):
    # scalar base: load first element
    base = tl.load(base_ptr)
    # result = base ** exponent + addition_value
    # pow via exp(exponent * ln(base))
    log_base = tl.log(base)
    result = tl.exp(exponent * log_base) + addition_value
    tl.store(out_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self, base, exponent, addition_value):
        super(ModelNew, self).__init__()
        self.base = torch.nn.Parameter(torch.tensor(base, dtype=torch.float32))
        self.exponent = exponent
        self.addition_value = addition_value

    def forward(self, x):
        out = torch.empty_like(self.base, dtype=torch.float32)
        _pow_add_kernel[(1,)](
            self.base,
            out,
            self.exponent,
            self.addition_value,
            BLOCK=1,
        )
        return out
