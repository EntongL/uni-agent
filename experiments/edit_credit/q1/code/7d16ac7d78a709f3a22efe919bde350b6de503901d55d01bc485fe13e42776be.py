import torch
import triton
import triton.language as tl


@triton.jit
def _add_div_kernel(X, OUT, ADD_VAL, DIV_VAL, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    x = tl.fadd(x, ADD_VAL)
    x = tl.fdiv(x, DIV_VAL)
    tl.store(OUT + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, add_value, div_value):
        super().__init__()
        self.add_value = add_value
        self.div_value = div_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _add_div_kernel[grid](x, out, self.add_value, self.div_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
