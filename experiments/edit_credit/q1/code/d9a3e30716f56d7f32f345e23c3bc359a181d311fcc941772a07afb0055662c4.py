import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_mul_kernel(x_ptr, out_ptr, n, mul_factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for offset in range(pid * BLOCK, n, npg * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.math.ceil(x) * mul_factor
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mul_factor):
        super(ModelNew, self).__init__()
        self.mul_factor = mul_factor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (256,)
        _ceil_mul_kernel[grid](x, out, n, self.mul_factor, BLOCK=BLOCK)
        return out
