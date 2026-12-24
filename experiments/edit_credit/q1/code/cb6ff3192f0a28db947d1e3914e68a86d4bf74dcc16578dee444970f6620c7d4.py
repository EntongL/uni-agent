import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # Newton-Raphson to solve cos(y) = x for y in [0, pi/2] (x in [0,1])
    # f(y) = cos(y) - x, f'(y) = -sin(y)
    # y_{n+1} = y_n - f/f' = y_n + (cos(y_n) - x)/sin(y_n)
    y = tl.full([BLOCK], 1.5707963267948966, dtype=tl.float32)  # pi/2
    for _ in range(6):
        s = tl.sin(y)
        c = tl.cos(y)
        y = y + (c - x) / s
    y = tl.maximum(y, 0.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _acos_clamp_kernel[grid](x, out, n, BLOCK=block)
        return out
