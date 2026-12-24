import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(x_ptr, out_ptr, n_elements, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    r = tl.math.rsqrt(x)
    # remainder for floats: x - floor(x / divisor) * divisor
    y = r - tl.math.floor(r / divisor) * divisor
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = max(1, triton.next_power_of_2(n_elements))
        grid = (1,)
        _rsqrt_remainder_kernel[grid](x, out, n_elements, self.divisor, BLOCK=BLOCK)
        return out
