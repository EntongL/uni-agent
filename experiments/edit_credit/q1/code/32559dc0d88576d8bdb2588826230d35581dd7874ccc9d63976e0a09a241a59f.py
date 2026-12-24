import torch
import triton
import triton.language as tl


@triton.jit
def _acos_isnan_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # acos(x) = atan2(sqrt(1 - x^2), x); NaN for |x| > 1
    one_minus = 1.0 - x * x
    y = tl.math.atan2(tl.sqrt(one_minus), x)
    result = tl.isnan(y)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _acos_isnan_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
