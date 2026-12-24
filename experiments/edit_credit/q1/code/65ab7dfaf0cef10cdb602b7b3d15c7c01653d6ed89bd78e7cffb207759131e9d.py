import torch
import triton
import triton.language as tl


@triton.jit
def _log_multiply_kernel(x_ptr, out_ptr, multiplier, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.log(x) * multiplier
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier):
        super(ModelNew, self).__init__()
        self.multiplier = multiplier

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _log_multiply_kernel[grid](x, out, self.multiplier, n_elements, BLOCK=BLOCK)
        return out
