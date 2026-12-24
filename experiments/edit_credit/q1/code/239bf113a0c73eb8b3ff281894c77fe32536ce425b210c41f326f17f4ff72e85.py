import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(x_ptr, out_ptr, n, divisor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    # torch.rsqrt(x) = 1 / sqrt(x)
    r = 1.0 / tl.sqrt(x)
    # torch.remainder(r, divisor): r - divisor * floor(r / divisor)
    q = r / divisor
    qf = tl.floor(q)
    rem = r - qf * divisor
    tl.store(out_ptr + offs, rem, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        _rsqrt_remainder_kernel[(256,)](
            x, out, n, self.divisor, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
