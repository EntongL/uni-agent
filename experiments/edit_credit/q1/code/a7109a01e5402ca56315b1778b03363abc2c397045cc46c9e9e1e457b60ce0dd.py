import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(x_ptr, out_ptr, divisor, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    rs = tl.math.rsqrt(x)
    q = tl.floor(rs / divisor)
    res = rs - divisor * q
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.input_size = input_size
        self.divisor = float(divisor)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _rsqrt_remainder_kernel[grid](x, out, self.divisor, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
