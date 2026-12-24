import torch
import triton
import triton.language as tl


@triton.jit
def _acos_isnan_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # Reference computes isnan(acos(x)). For a real input, acos(x) is NaN
    # exactly when |x| > 1 (or x is NaN). Detect that with plain arithmetic:
    # clamp the inner radicand so that |x|>1 (or x NaN) yields a NaN result,
    # and a real input in [-1, 1] yields a finite value.
    neg = -x
    lo = tl.minimum(neg, 1.0)
    hi = tl.maximum(neg, -1.0)
    inner = tl.minimum(lo, hi)
    y = tl.sqrt(inner)
    result = tl.math.isnan(y)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _acos_isnan_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
