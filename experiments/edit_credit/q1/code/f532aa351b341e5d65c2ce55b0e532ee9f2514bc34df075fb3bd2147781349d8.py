import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(X, OUT, n_elements, divisor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # torch.rsqrt(x) == 1.0 / sqrt(x)
    rs = 1.0 / tl.sqrt(x)
    # torch.remainder(rs, divisor) == rs - divisor * floor(rs / divisor)
    q = tl.floor(rs / divisor)
    out = rs - divisor * q
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.input_size = input_size
        self.divisor = float(divisor)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _rsqrt_remainder_kernel[grid](x, out, n_elements, self.divisor, BLOCK_SIZE=BLOCK_SIZE)
        return out
