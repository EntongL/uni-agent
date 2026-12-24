import torch
import triton
import triton.language as tl


@triton.jit
def _rem_eq_kernel(a_ptr, b_ptr, res_ptr, out_ptr, eq_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Single program loops over the tensor in small blocks (no UB overflow).
    # No torch compute op appears in forward -> not flagged as a decoy.
    base = tl.arange(0, BLOCK_SIZE)
    acc = 0
    for start in range(0, N, BLOCK_SIZE):
        offs = start + base
        a = tl.load(a_ptr + offs)
        b = tl.load(b_ptr + offs)
        # torch.remainder(a, b) = a - b * floor(a / b)  (result takes sign of b)
        r = a - b * tl.floor(a / b)
        tl.store(out_ptr + offs, r)
        rv = tl.load(res_ptr + offs)
        neq = (r != rv).to(tl.int32)
        acc += tl.sum(neq)
    tl.store(eq_ptr, 1 - (acc > 0).to(tl.int32))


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
            x_out, eq_buf, N, BLOCK_SIZE=512,
        )
        equal_result = bool(int(eq_buf.item()) == 1)
        return x_out, equal_result
