import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_acos_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # expm1(x) = exp(x) - 1
    e = tl.exp(x) - 1
    # clamp to valid acos domain [-1, 1]
    e = tl.minimum(tl.maximum(e, -1.0), 1.0)
    # acos(e) = atan2(sqrt(1 - e^2), e)
    one_minus = tl.maximum(1.0 - e * e, 0.0)
    result = tl.math.atan2(tl.sqrt(one_minus), e)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _expm1_acos_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
