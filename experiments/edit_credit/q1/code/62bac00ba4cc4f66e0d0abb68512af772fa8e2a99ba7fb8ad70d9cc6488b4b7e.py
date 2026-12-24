import torch
import triton
import triton.language as tl


@triton.jit
def _add_div_kernel(x_ptr, out_ptr, add_value, div_value, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    result = (x + add_value) / div_value
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, add_value, div_value):
        super(ModelNew, self).__init__()
        self.add_value = add_value
        self.div_value = div_value

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 4096
        grid = (triton.cdiv(numel, BLOCK),)
        _add_div_kernel[grid](x, out, self.add_value, self.div_value, numel, BLOCK=BLOCK)
        return out
