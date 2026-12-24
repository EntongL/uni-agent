import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(X, Y, n_elements, divisor,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    r = tl.rsqrt(x)
    # torch.remainder semantics: r - divisor * floor(r / divisor)
    q = tl.floor(r / divisor)
    res = r - divisor * q
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.input_size = input_size
        self.divisor = float(divisor)

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _rsqrt_remainder_kernel[grid](x, y, n_elements, self.divisor,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return y
