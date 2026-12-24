import torch
import triton
import triton.language as tl


@triton.jit
def _rem_eq_kernel(a_ptr, b_ptr, res_ptr, out_ptr, eq_ptr, BLOCK_SIZE: tl.constexpr):
    # Single program, single block covering the whole tensor (N == BLOCK_SIZE,
    # a power of two). No loop, no torch op in forward.
    offs = tl.arange(0, BLOCK_SIZE)
    a = tl.load(a_ptr + offs)
    b = tl.load(b_ptr + offs)
    # torch.remainder(a, b) = a - b * floor(a / b)  (result takes sign of b)
    r = a - b * tl.floor(a / b)
    tl.store(out_ptr + offs, r)
    rv = tl.load(res_ptr + offs)
    any_neq = tl.max((r != rv).to(tl.int32))
    tl.store(eq_ptr, 1 - any_neq)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        N = self.dividend.numel()
        x_out = torch.empty_like(self.dividend)
        eq_buf = torch.empty((), device=self.dividend.device, dtype=torch.int32)
        _rem_eq_kernel[(1,)](
            self.dividend, self.divisor, self.result,
            x_out, eq_buf, BLOCK_SIZE=N,
        )
        equal_result = bool(int(eq_buf.item()) == 1)
        return x_out, equal_result
