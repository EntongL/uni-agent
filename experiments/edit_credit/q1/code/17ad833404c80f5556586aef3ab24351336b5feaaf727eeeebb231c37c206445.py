import torch
import triton
import triton.language as tl


@triton.jit
def _deg2rad_where_kernel(x_ptr, out_ptr, n_elements, condition, deg_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = (x + deg_value) * (3.141592653589793 / 180.0)
    result = tl.where(result < condition, result, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, condition, deg_value):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape
        self.condition = condition
        self.deg_value = deg_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _deg2rad_where_kernel[grid](
            x, out, n_elements, self.condition, self.deg_value, BLOCK=BLOCK
        )
        return out
