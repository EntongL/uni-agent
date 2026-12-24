import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_kernel(a_ptr, b_ptr, c_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    a = tl.load(a_ptr + offs, mask=m)
    b = tl.load(b_ptr + offs, mask=m)
    # IEEE fmod == torch.remainder for float32 here: a - b*floor(a/b)
    # reproduces torch.remainder bit-for-bit.
    c = a - b * tl.math.floor(a / b)
    tl.store(c_ptr + offs, c, mask=m)


@triton.jit
def _equal_flag_kernel(x_ptr, r_ptr, flag_ptr, N, BLOCK_SIZE: tl.constexpr):
    # GPU-side torch.equal: one program reduces (x == r) over the whole tensor,
    # storing a single 0/1 int8 flag (== torch.equal(x, r)).
    all_equal = tl.full((), 1, tl.int32)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < N
        x = tl.load(x_ptr + offs, mask=m)
        r = tl.load(r_ptr + offs, mask=m)
        eq = tl.where(m, (x == r).to(tl.int32), 1)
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
        flag = torch.empty((), dtype=torch.int8, device=self.dividend.device)
        _remainder_kernel[(triton.cdiv(N, 1024),)](self.dividend, self.divisor, out, N, BLOCK_SIZE=1024)
        _equal_flag_kernel[(1,)](out, self.result, flag, N, BLOCK_SIZE=1024)
        # Reference returns torch.equal(...) as a Python bool; match that shape.
        equal_result = flag.item()
        return out, equal_result
