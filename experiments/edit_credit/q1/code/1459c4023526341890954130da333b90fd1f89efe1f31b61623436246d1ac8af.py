import torch
import triton
import triton.language as tl


@triton.jit
def _neg_div_kernel(x_ptr, out_ptr, divisor, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    result = -x / divisor
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _neg_div_kernel[grid](x, out, self.divisor, N, BLOCK=BLOCK)
        return out
