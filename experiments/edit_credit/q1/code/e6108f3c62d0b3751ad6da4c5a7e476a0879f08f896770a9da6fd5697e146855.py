import torch
import triton
import triton.language as tl


@triton.jit
def _scale_kernel(x_ptr, out_ptr, scale, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(out_ptr + offs, scale * x)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.scale = float(dividend) / float(divisor)

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(numel, BLOCK),)
        _scale_kernel[grid](x, out, self.scale, BLOCK=BLOCK)
        return out
