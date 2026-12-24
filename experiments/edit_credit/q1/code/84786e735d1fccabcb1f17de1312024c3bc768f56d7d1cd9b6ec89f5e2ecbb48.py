import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_min_kernel(X, Y, MIN_VAL, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # acos domain [-1,1]; inputs are already clipped but be safe
    x = tl.maximum(x, -1.0)
    x = tl.minimum(x, 1.0)
    # acos(x) = atan2(sqrt(1 - x^2), x), valid for x in [-1, 1]
    one_minus = tl.maximum(0.0, 1.0 - x * x)
    r = tl.math.atan2(tl.sqrt(one_minus), x)
    r = tl.maximum(r, MIN_VAL)
    tl.store(Y + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, self.min_value, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
