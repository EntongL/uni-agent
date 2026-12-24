import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_where_kernel(x_ptr, out_ptr, n_elements, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(0, n_elements, BLOCK * num_progs):
        idx = off + pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        r = tl.fmod(x, divisor)
        result = tl.where(r == 0.0, x, divisor)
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
        grid = (256,)
        _fmod_where_kernel[grid](
            x, out, n_elements, self.divisor, BLOCK=4096,
            num_warps=8,
        )
        return out
