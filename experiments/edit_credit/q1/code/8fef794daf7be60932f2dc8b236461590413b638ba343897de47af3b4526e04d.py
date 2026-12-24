import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_where_kernel(x_ptr, out_ptr, n_elements, divisor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    block_start = pid * BLOCK_SIZE
    while block_start < n_elements:
        offs = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        fmod_result = tl.math.fmod(x, divisor)
        result = tl.where(fmod_result == 0.0, x, divisor)
        tl.store(out_ptr + offs, result, mask=mask)
        block_start += num_progs * BLOCK_SIZE


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_channels, divisor_channels, divisor):
        super(ModelNew, self).__init__()
        self.dividend_channels = dividend_channels
        self.divisor_channels = divisor_channels
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _fmod_where_kernel[grid](
            x, out, n_elements, self.divisor,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=4,
        )
        return out
