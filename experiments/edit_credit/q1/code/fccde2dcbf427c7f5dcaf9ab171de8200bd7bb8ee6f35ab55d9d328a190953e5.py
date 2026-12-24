import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_equal_kernel(a_ptr, b_ptr, ref_ptr, out_ptr, allout_ptr, n_elements,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    ref = tl.load(ref_ptr + offs, mask=mask)

    # torch.remainder(a, b) == C-remainder: a - floor(a / b) * b
    q = tl.floor(a / b)
    r = a - q * b
    tl.store(out_ptr + offs, r, mask=mask)

    # bit-exact per-element equality flag (bool), folded into the same kernel
    eq = (r == ref)
    tl.store(allout_ptr + offs, eq, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        dividend = self.dividend
        divisor = self.divisor
        result = self.result

        ndim = dividend.dim()
        a = dividend.reshape(1, -1) if ndim == 1 else dividend
        b = divisor.reshape(1, -1) if ndim == 1 else divisor
        ref = result.reshape(1, -1) if ndim == 1 else result

        out = torch.empty_like(dividend)
        out_view = out.reshape(1, -1) if ndim == 1 else out

        n_elements = dividend.numel()
        allout = torch.empty((max(n_elements, 1),), dtype=torch.bool, device=dividend.device)
        allout_view = allout.reshape(1, -1)

        BLOCK_SIZE = 128
        num_programs = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        if num_programs == 0:
            num_programs = 1

        _remainder_equal_kernel[(num_programs,)](
            a, b, ref, out_view, allout_view, n_elements, BLOCK_SIZE=BLOCK_SIZE
        )

        eq_all = torch.all(allout)
        return out, eq_all
