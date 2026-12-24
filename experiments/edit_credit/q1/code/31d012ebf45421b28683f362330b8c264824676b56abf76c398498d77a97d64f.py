import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_mul_kernel(x_ptr, y_ptr, n_elements, mul_factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.ceil(x) * mul_factor
        tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mul_factor):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.mul_factor = mul_factor

    def forward(self, x):
        n_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK = 1024
        grid = (256,)
        _ceil_mul_kernel[grid](
            x, y, n_elements, self.mul_factor, BLOCK=BLOCK,
        )
        return y
