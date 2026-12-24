import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(x_ptr, out_ptr, n_elements, divisor,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    r = tl.math.rsqrt(x)
    r = r.to(tl.float32)
    # torch.remainder semantics: r - floor(r / divisor) * divisor
    q = tl.floor(r / divisor)
    res = r - q * divisor
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _rsqrt_remainder_kernel[grid](x, out, n, float(self.divisor),
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
