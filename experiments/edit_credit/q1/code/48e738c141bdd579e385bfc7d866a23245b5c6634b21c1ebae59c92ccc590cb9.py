import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(X, Y, divisor, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    r = tl.rsqrt(x)
    d = divisor.to(tl.float32)
    # IEEE remainder: r - trunc(r / divisor) * divisor
    q = tl.math.div_rn(r, d)
    qtrunc = tl.where(q >= 0, tl.floor(q), tl.ceil(q))
    rem = r - qtrunc * d
    tl.store(Y + offsets, rem, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.input_size = input_size
        self.divisor = divisor

    def forward(self, x):
        n = x.numel()
        x = x.contiguous()
        y = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _rsqrt_remainder_kernel[grid](x, y, self.divisor, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
