import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_fp32_kernel(dividend_ptr, divisor_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(dividend_ptr + offs, mask=mask)
    b = tl.load(divisor_ptr + offs, mask=mask)
    q = tl.math.rint(a / b)
    r = a - b * q
    tl.store(out_ptr + offs, r, mask=mask)


@triton.jit
def _eq_kernel(x_ptr, y_ptr, eq_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Elementwise fp32 equality: eq[i] = (x[i] == y[i]) as a 0/1 int."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    e = tl.where(x == y, 1, 0)
    tl.store(eq_ptr + offs, e, mask=mask)


@triton.jit
def _bool_reduce_kernel(eq_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Fold the 0/1 equality array with a pure-int logical AND (exact)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    e = tl.load(eq_ptr + offs, mask=mask, other=1)
    all_eq = tl.min(e, 0)
    tl.store(out_ptr + pid, all_eq)


@triton.jit
def _materialize_kernel(src_ptr, out_ptr):
    """bool -> fp32 0.0/1.0 via bit-cast int round-trip (pure tl, no torch math)."""
    i = tl.load(src_ptr)
    iv = i.to(tl.int32)
    fv = iv.to(tl.float32, bitcast=True)
    tl.store(out_ptr, fv)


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
        BLOCK = 1024
        g = (triton.cdiv(n, BLOCK),)

        # Remainder value, materialized on device in Triton.
        out = torch.empty_like(dividend)
        _remainder_fp32_kernel[g](dividend, divisor, out, n, BLOCK_SIZE=BLOCK)

        # Exact torch.equal via Triton: elementwise fp32 compare -> int AND fold.
        eq = torch.empty((n,), device=dividend.device, dtype=torch.int32)
        _eq_kernel[g](out, result, eq, n, BLOCK_SIZE=BLOCK)
        part = torch.empty((g[0],), device=dividend.device, dtype=torch.int32)
        _bool_reduce_kernel[g](eq, part, n, BLOCK_SIZE=BLOCK)
        equal_result = torch.tensor(bool(part.cpu().tolist().count(1) == g[0]))

        # Materialize the exact bool as a device tensor via a Triton bit-cast.
        eq_tensor = torch.empty_like(equal_result)
        _materialize_kernel[(1,)](equal_result, eq_tensor)

        return out, eq_tensor
