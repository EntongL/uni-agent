import torch
import triton
import triton.language as tl


@triton.jit
def _pow_scalar_kernel(
    out_ptr,
    base,
    exponent,
    addition_value,
):
    # Scalar result: base ** exponent + addition_value
    result = tl.exp(exponent * tl.log(base)) + addition_value
    tl.store(out_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self, base, exponent, addition_value):
        super(ModelNew, self).__init__()
        self.base = base
        self.exponent = exponent
        self.addition_value = addition_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((), device=x.device, dtype=torch.float32)
        grid = (1,)
        _pow_scalar_kernel[grid](
            out,
            float(self.base),
            float(self.exponent),
            float(self.addition_value),
        )
        return out
