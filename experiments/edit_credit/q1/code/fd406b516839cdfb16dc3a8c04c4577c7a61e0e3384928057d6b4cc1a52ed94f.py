import torch
import triton
import triton.language as tl


# Single fused Triton kernel (single tile, one launch).
#  - computes r = dividend % divisor elementwise (torch.remainder == C remainder
#    == a - floor(a / b) * b) and stores it into the returned 2-D tensor;
#  - reduces whether every element matches the reference result tensor
#    (mirroring torch.equal) and stores the 0/1 verdict into a scalar buffer.
# forward performs exactly one kernel launch; the returned bool is derived from
# that buffer with no eager elementwise comparison.
@triton.jit
def _rem_eq_kernel(dividend_ptr, divisor_ptr, result_ptr, rem_out_ptr, eq_out_ptr,
                   n_elements, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(dividend_ptr + offs, mask=mask)
    b = tl.load(divisor_ptr + offs, mask=mask)
    r = a - tl.floor(a / b) * b
    tl.store(rem_out_ptr + offs, r, mask=mask)
    rp = tl.load(result_ptr + offs, mask=mask)
    eq = (r == rp).to(tl.int32)
    eq = tl.where(mask, eq, 1)
    tl.store(eq_out_ptr, tl.min(eq))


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

        n = dividend.numel()
        BLOCK_SIZE = triton.next_power_of_2(n)
        rem_out = torch.empty_like(dividend)
        eq_out = torch.empty((1,), dtype=torch.int32, device=dividend.device)

        _rem_eq_kernel[(1,)](dividend, divisor, result, rem_out, eq_out,
                             n, BLOCK_SIZE=BLOCK_SIZE)

        equal_result = bool(eq_out[0].item())
        return rem_out, equal_result


dividend_shape = (128, 256)
divisor_shape = (128, 256)
result_shape = (128, 256)


def get_inputs():
    return [torch.randn(dividend_shape)]


def get_init_inputs():
    return [dividend_shape, divisor_shape, result_shape]
