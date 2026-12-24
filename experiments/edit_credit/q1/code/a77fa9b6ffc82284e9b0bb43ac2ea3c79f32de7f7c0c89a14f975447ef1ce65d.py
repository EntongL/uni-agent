import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_tanh_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    isneg = tl.where(x == float('-inf'), 1.0, 0.0)
    result = tl.math.tanh(isneg)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _isneginf_tanh_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
