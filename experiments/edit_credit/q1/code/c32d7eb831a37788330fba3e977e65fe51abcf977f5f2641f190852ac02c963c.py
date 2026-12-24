import torch
import triton
import triton.language as tl


@triton.jit
def _acos_isnan_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) = atan2(sqrt(1 - x*x), x)
    inner = 1.0 - x * x
    y = tl.sqrt(tl.maximum(inner, 0.0))
    a = tl.atan2(y, x)
    # For |x| > 1, acos(x) is NaN; for NaN input, NaN propagates.
    out_of_range = (x < -1.0) | (x > 1.0) | (x != x)
    result = tl.isnan(a) | out_of_range
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 128
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _acos_isnan_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
