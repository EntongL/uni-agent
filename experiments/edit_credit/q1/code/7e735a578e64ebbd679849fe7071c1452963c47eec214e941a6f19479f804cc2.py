import torch
import triton
import triton.language as tl


@triton.jit
def _rem_eq_full(a_ptr, b_ptr, r_ptr, res_ptr, flag_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Single program over the whole tensor.
    #   r = a - b * floor(a / b)   ==  torch.remainder(a, b)  (IEEE fmod, bit-exact for f32)
    # and fold (r == self.result) over every element into one 0/1 flag (== torch.equal).
    all_equal = tl.full((), 1, tl.int32)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < N
        a = tl.load(a_ptr + offs, mask=m)
        b = tl.load(b_ptr + offs, mask=m)
        r = a - b * tl.math.floor(a / b)
        tl.store(r_ptr + offs, r, mask=m)
        rp = tl.load(res_ptr + offs, mask=m)
        eq = tl.where(m, (r == rp).to(tl.int32), 1)
        all_equal = all_equal & tl.min(eq, 0)
    tl.store(flag_ptr, tl.cast(all_equal == 1, tl.int8))


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        N = self.dividend.numel()
        out = torch.empty_like(self.dividend)
        flag = torch.empty((1,), dtype=torch.int8, device=self.dividend.device)
        _rem_eq_full[(1,)](self.dividend, self.divisor, out, self.result, flag, N, BLOCK_SIZE=1024)
        equal_result = torch.tensor(flag.item(), dtype=torch.bool)
        return out, equal_result
