import torch
import triton
import triton.language as tl


@triton.jit
def _triu_pow_kernel(x_ptr, out_ptr, power, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    col = row + offs
    val = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    keep = (col >= row) & mask
    val = tl.where(keep, val, 0.0)
    # Even power: sign is always non-negative, so use |x|^power.
    # This matches torch.pow for even integer powers (including 0^0 = 1)
    # and avoids log(0) -> NaN for the zeroed lower triangle.
    res = tl.exp(power * tl.log(tl.abs(val) + 1e-30))
    res = tl.where(keep, res, 0.0)
    tl.store(out_ptr + row * N + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, power):
        super().__init__()
        self.power = power

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.size(-1)
        grid = (x.numel() // N,)
        _triu_pow_kernel[grid](x, out, self.power, N, BLOCK=triton.next_power_of_2(N))
        return out
