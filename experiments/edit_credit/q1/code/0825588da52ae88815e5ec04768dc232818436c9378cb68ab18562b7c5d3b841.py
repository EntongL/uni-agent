import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_min_kernel(X, Y, MINV, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    half_pi = tl.full((BLOCK_SIZE,), 3.14159265358979323846264338327950288, tl.float32) * 0.5
    a = half_pi - tl.math.asin(x)
    out = tl.maximum(a, MINV)
    tl.store(Y + offs, out)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        y = torch.empty_like(x)
        minv = float(self.min_value)
        _acos_clamp_min_kernel[grid](x, y, minv, BLOCK_SIZE=BLOCK_SIZE)
        return y
