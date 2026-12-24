import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, out_ptr, n_elements, dividend, divisor,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_size = tl.num_programs(0)
    start = pid * BLOCK_SIZE
    for off in range(start, start + BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        r = x - dividend * tl.floor(x / dividend)
        ge = r >= divisor
        tl.store(out_ptr + idx, ge, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x, dtype=torch.bool)
        BLOCK_SIZE = 1024
        grid = (256,)
        _fmod_ge_kernel[grid](x, out, n_elements, self.dividend, self.divisor,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out
