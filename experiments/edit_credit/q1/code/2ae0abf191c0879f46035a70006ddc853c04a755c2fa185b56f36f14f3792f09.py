import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_mul_kernel(x_ptr, out_ptr, mul_factor, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.ceil(x) * mul_factor
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mul_factor):
        super(ModelNew, self).__init__()
        self.mul_factor = mul_factor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _ceil_mul_kernel[grid](
            x,
            out,
            self.mul_factor,
            n_elements,
            BLOCK=BLOCK,
        )
        return out
