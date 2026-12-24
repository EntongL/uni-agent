import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_sqrt_kernel(condition_ptr, x_ptr, y_ptr, out_ptr, n_elements,
                        condition, x_val, y_val, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    cond_in = tl.load(condition_ptr + offs, mask=mask, other=0.0)
    x_in = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y_in = tl.load(y_ptr + offs, mask=mask, other=0.0)
    condition = tl.where(cond_in > condition, x_val, y_val)
    result = tl.where(condition > 0, tl.sqrt(x_in), x_in)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition, x, y):
        super().__init__()
        self.condition = condition
        self.x = x
        self.y = y

    def forward(self, condition_input, x_input, y_input):
        out = torch.empty_like(x_input)
        n_elements = x_input.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _where_sqrt_kernel[grid](
            condition_input, x_input, y_input, out, n_elements,
            self.condition, self.x, self.y, BLOCK=BLOCK,
        )
        return out
