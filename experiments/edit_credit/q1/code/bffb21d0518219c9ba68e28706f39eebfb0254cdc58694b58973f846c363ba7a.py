import torch
import triton
import triton.language as tl


@triton.jit
def _rem_eqelem_kernel(a_ptr, b_ptr, res_ptr, out_ptr, neq_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Multi-program elementwise pass: compute remainder and per-block
    # mismatch flag (no in-kernel reduction here).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    # torch.remainder(a, b) = a - b * floor(a / b)  (result takes sign of b)
    r = a - b * tl.floor(a / b)
    tl.store(out_ptr + offs, r, mask=mask)
    rv = tl.load(res_ptr + offs, mask=mask)
    m = tl.where(mask, (r != rv).to(tl.int32), 0)
    tl.store(neq_ptr + pid, m.max())


@triton.jit
def _reduce_kernel(neq_ptr, eq_ptr, NB, BLOCK_SIZE: tl.constexpr):
    # Single program reduces the per-block mismatch flags into one scalar.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NB
    m = tl.load(neq_ptr + offs, mask=mask, other=0)
    any_neq = tl.max(tl.where(mask, m, 0))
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
        BLOCK_SIZE = 256
        num_blocks = triton.cdiv(N, BLOCK_SIZE)
        neq_buf = torch.empty((num_blocks,), device=self.dividend.device, dtype=torch.int32)
        _rem_eqelem_kernel[(num_blocks,)](
            self.dividend, self.divisor, self.result,
            x_out, neq_buf, N, BLOCK_SIZE=BLOCK_SIZE,
        )
        eq_buf = torch.empty((), device=self.dividend.device, dtype=torch.int32)
        RB = max(1, triton.next_power_of_2(num_blocks))
        _reduce_kernel[(1,)](neq_buf, eq_buf, num_blocks, BLOCK_SIZE=RB)
        equal_result = bool(int(eq_buf.item()) == 1)
        return x_out, equal_result
