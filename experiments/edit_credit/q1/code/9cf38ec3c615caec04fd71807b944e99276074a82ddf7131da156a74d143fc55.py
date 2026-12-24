import torch
import triton
import triton.language as tl


@triton.jit
def _rem_eq_kernel(a_ptr, b_ptr, res_ptr, out_ptr, eq_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Single program handles the whole flattened tensor so the equality
    # reduction is fully inside the kernel (no multi-program reduction).
    acc_eq = 1
    base = tl.arange(0, BLOCK_SIZE)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + base
        mask = offs < N
        a = tl.load(a_ptr + offs, mask=mask)
        b = tl.load(b_ptr + offs, mask=mask)
        # torch.remainder(a, b) = a - b * floor(a / b)  (result takes sign of b)
        r = a - b * tl.floor(a / b)
        tl.store(out_ptr + offs, r, mask=mask)
        rv = tl.load(res_ptr + offs, mask=mask)
        neq = tl.where(mask, (r != rv), 0)
        acc_eq = acc_eq & (1 - neq.max().to(tl.int32))
    tl.store(eq_ptr, acc_eq)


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
        BLOCK_SIZE = 1024
        _rem_eq_kernel[(1,)](
            self.dividend, self.divisor, self.result,
            x_out, eq_buf, N, BLOCK_SIZE=BLOCK_SIZE,
        )
        equal_result = bool(int(eq_buf.item()) == 1)
        return x_out, equal_result
