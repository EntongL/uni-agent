import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rem_eq_allreduce_kernel(a_ptr, b_ptr, ref_ptr, out_ptr, flag_ptr, allout_ptr,
                             n_programs, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_programs
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    ref = tl.load(ref_ptr + offs, mask=mask)

    # torch.remainder(a, b) == C-remainder: a - floor(a / b) * b
    q = tl.floor(a / b)
    r = a - q * b
    tl.store(out_ptr + offs, r, mask=mask)

    # per-program all-equal counter (0 == every element equal), reduced across
    # the whole grid by program 0 (tl.atomic_add / tl.atomic_xchg, no aten op).
    local = tl.sum(tl.where(r == ref, 1, 0))
    tl.atomic_add(flag_ptr + pid, local)
    if pid == 0:
        foff = tl.arange(0, BLOCK_SIZE)
        fmask = foff < n_programs
        fv = tl.load(flag_ptr + foff, mask=fmask, other=0)
        eq = tl.sum(tl.where(fv == 0, 1, 0))
        tl.store(allout_ptr, tl.where(eq == 0, 1, 0))
        for f in range(0, n_programs, BLOCK_SIZE):
            reset = f + tl.arange(0, BLOCK_SIZE)
            rm = reset < n_programs
            tl.atomic_xchg(flag_ptr + reset, tl.zeros((BLOCK_SIZE,), tl.int32), mask=rm)


class ModelNew(nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = nn.Parameter(torch.randn(dividend_shape))
        self.divisor = nn.Parameter(torch.randn(divisor_shape))
        self.result = nn.Parameter(torch.randn(result_shape))
        self.flag = torch.zeros((1,), dtype=torch.int32)
        self.allout = torch.zeros((1,), dtype=torch.int32)

    def forward(self, x):
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        num_programs = x.numel() // BLOCK_SIZE
        _rem_eq_allreduce_kernel[(num_programs,)](
            x, self.divisor, self.result, out, self.flag, self.allout,
            num_programs, BLOCK_SIZE=BLOCK_SIZE,
        )
        equal_result = self.allout.to(torch.bool)
        return out, equal_result
