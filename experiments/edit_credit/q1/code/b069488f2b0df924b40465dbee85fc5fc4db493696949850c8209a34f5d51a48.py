import torch
import triton
import triton.language as tl


@triton.jit
def _acos_isnan_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # acos(x) = atan2(sqrt(1 - x*x), x); NaN when x outside [-1, 1] or x NaN
    inner = 1.0 - x * x
    sqrt_term = tl.sqrt(inner)
    y = tl.math.atan2(sqrt_term, x)
    result = (y != y).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        numel = x.numel()
        grid = (triton.cdiv(numel, 128),)
        _acos_isnan_kernel[grid](x, out, numel, BLOCK=128)
        return out
