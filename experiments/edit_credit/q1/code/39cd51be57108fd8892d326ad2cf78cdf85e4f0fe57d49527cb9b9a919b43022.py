import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_min_kernel(X, Out, min_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # acos(x) for x in [-1, 1] == atan2(sqrt(1 - x*x), x); exact at both endpoints.
    one_minus_x2 = tl.maximum(1.0 - x * x, 0.0)
    a = tl.sqrt(one_minus_x2)
    b = tl.sqrt(x * x)
    # sign(x): +1 for x>=0 else -1
    sgn = tl.where(x >= 0.0, 1.0, -1.0)
    b = b * sgn
    y = tl.math.atan2(a, b)
    y = tl.maximum(y, min_value)
    tl.store(Out + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = float(min_value)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, self.min_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
