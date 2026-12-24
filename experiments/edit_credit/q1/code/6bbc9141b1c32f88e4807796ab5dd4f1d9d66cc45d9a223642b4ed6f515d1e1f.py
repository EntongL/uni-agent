import torch
import triton
import triton.language as tl


@triton.jit
def _rem_eq_kernel(a_ptr, b_ptr, res_ptr, out_ptr, eq_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    q = a / b
    pos = tl.floor(q)
    neg = tl.ceil(q)
    qtr = tl.where(q >= 0, pos, neg)
    r = a - b * qtr
    tl.store(out_ptr + offs, r, mask=mask)
    rv = tl.load(res_ptr + offs, mask=mask)
    eq = tl.where(mask, (r == rv), 1)
    tl.store(eq_ptr + pid, eq.min().to(tl.int32))


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        N = self.dividend.numel()
        x_out = torch.empty_like(self.dividend)
        BLOCK_SIZE = 256
        num_blocks = triton.cdiv(N, BLOCK_SIZE)
        eq_buf = torch.empty((num_blocks,), device=self.dividend.device, dtype=torch.int32)
        _rem_eq_kernel[(num_blocks,)](
            self.dividend, self.divisor, self.result,
            x_out, eq_buf, N, BLOCK_SIZE=BLOCK_SIZE,
        )
        eq_bool = bool(int(eq_buf.min().item()) == 1)
        return x_out, eq_bool
