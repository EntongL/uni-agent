import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_mul_kernel(x_ptr, out_ptr, n_elements, mul_factor,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.math.ceil(x) * mul_factor
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mul_factor):
        super().__init__()
        self.input_size = input_size
        self.mul_factor = mul_factor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _ceil_mul_kernel[grid](
            x, out, n_elements, self.mul_factor,
            BLOCK=BLOCK,
        )
        return out
