import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_mul_kernel(x_ptr, out_ptr, n, factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, n, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.math.ceil(x) * factor
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mul_factor):
        super(ModelNew, self).__init__()
        self.mul_factor = mul_factor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        _ceil_mul_kernel[grid](x, out, n, self.mul_factor, BLOCK=1024)
        return out
