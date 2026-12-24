import torch
import triton
import triton.language as tl


@triton.jit
def _triu_pow_kernel(x_ptr, y_ptr, power, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    row = offs // N
    col = offs % N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    keep = col >= row
    x = tl.where(keep, x, 0.0)
    y = tl.math.pow(x, power)
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, power):
        super(ModelNew, self).__init__()
        self.power = power

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _triu_pow_kernel[grid](x, out, self.power, N, BLOCK=BLOCK)
        return out
