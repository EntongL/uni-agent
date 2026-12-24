import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, nprog * BLOCK):
        mask = offset < n_elements
        ptr = x_ptr + offset
        x = tl.load(ptr, mask=mask)
        y = tl.math.ceil(x)
        tl.store(out_ptr + offset, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mul_factor):
        super(ModelNew, self).__init__()
        self.mul_factor = float(mul_factor)

    def forward(self, x):
        ceiled = torch.empty_like(x)
        n_elements = x.numel()
        grid = (256,)
        _ceil_kernel[grid](
            x, ceiled, n_elements,
            BLOCK=1024,
        )
        return torch.mul(ceiled, self.mul_factor)
