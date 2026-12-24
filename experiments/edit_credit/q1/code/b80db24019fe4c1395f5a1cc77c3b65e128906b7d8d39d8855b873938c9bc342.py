import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_acos_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.exp(x) - 1.0
    # acos(y) = atan2(sqrt(1 - y^2), y)
    one = tl.sqrt(tl.maximum(1.0 - y * y, 0.0))
    y = tl.math.atan2(one, y)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _expm1_acos_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
