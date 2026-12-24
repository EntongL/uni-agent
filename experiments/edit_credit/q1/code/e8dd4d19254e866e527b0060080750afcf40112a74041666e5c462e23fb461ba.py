import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_where_kernel(x_ptr, out_ptr, n_elements, divisor, BLOCK_SIZE: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for block_start in range(pid * BLOCK_SIZE, n_elements, num_progs * BLOCK_SIZE):
        idx = block_start + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        fmod_result = x - divisor * tl.floor(x / divisor)
        result = tl.where(fmod_result == 0.0, x, divisor)
        tl.store(out_ptr + idx, result, mask=mask)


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
