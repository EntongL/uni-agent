import torch
import triton
import triton.language as tl


@triton.jit
def _add_nantonom_scale_kernel(X, Y, OUT, total, scale_factor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    s = x + y
    nan = (s != s)
    posinf = (s == float("inf"))
    neginf = (s == float("-inf"))
    MAXF = 3.4028234663852886e38
    MINF = -3.4028234663852886e38
    s = tl.where(nan, 0.0, s)
    s = tl.where(posinf, MAXF, s)
    s = tl.where(neginf, MINF, s)
    o = s * scale_factor
    tl.store(OUT + offs, o, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x, y):
        orig_shape = x.shape
        xf = x.reshape(-1)
        yf = y.reshape(-1)
        total = xf.numel()
        out = torch.empty_like(xf)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _add_nantonom_scale_kernel[grid](xf, yf, out, total, self.scale_factor, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
