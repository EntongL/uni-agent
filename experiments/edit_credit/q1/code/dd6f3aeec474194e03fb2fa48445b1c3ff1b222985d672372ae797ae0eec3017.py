import torch
import triton
import triton.language as tl


@triton.jit
def _div_remainder_kernel(x_ptr, out_ptr, denominator, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    q = tl.math.div_rn(x, denominator)
    result = tl.math.remainder(q, 2)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, denominator):
        super(ModelNew, self).__init__()
        self.denominator = denominator

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 128
        grid = ((N + BLOCK - 1) // BLOCK,)
        _div_remainder_kernel[grid](x, out, self.denominator, N, BLOCK=BLOCK)
        return out
