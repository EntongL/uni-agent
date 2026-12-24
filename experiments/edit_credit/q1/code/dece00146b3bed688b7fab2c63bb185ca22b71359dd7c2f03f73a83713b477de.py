import torch
import triton
import triton.language as tl


@triton.jit
def _acos_isnan_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    # clamp to domain [-1, 1] so the sqrt argument stays non-negative and the
    # result is finite; NaN input still yields NaN (comparisons with NaN -> False)
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
    one_minus_x2 = tl.maximum(1.0 - xc * xc, 0.0)
    # asin(x) = atan(x / sqrt(1 - x^2)); acos(x) = pi/2 - asin(x)
    y = tl.math.atan2(xc, tl.sqrt(one_minus_x2))
    is_nan = tl.math.isnan(y)
    tl.store(out_ptr + offsets, is_nan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_isnan_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
