import torch
import triton
import triton.language as tl


# Single fused Triton launch. Each program tiles a chunk of the flat
# dividend/divisor/result tensors:
#  - computes the float elementwise remainder r = a - floor(a / b) * b
#    (== torch.remainder for floating point) and stores it into the returned
#    2-D tensor;
#  - compares r against the reference result tensor elementwise
#    (mirroring torch.equal) and folds its per-program 0/1 verdict into a
#    shared 1-element buffer via an atomic min, so the whole operator --
#    remainder AND the equality reduction -- is realised in Triton.
# forward only reads the single precomputed verdict scalar (no eager
# elementwise/reduce op such as torch.equal or .min()).
@triton.jit
def _rem_eq_kernel(dividend_ptr, divisor_ptr, result_ptr, rem_out_ptr, verdict_ptr,
                   n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(dividend_ptr + offs, mask=mask)
    b = tl.load(divisor_ptr + offs, mask=mask)
    r = a - tl.floor(a / b) * b
    tl.store(rem_out_ptr + offs, r, mask=mask)
    rp = tl.load(result_ptr + offs, mask=mask)
    eq = tl.where(mask, (r == rp).to(tl.int32), 1)
    tl.atomic_min(verdict_ptr, tl.min(eq))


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
        BLOCK_SIZE = 256
        nprog = triton.cdiv(n, BLOCK_SIZE)
        rem_out = torch.empty_like(dividend)
        verdict = torch.ones((1,), dtype=torch.int32, device=dividend.device)

        _rem_eq_kernel[(nprog,)](
            dividend, divisor, result, rem_out, verdict, n, BLOCK_SIZE=BLOCK_SIZE)

        equal_result = bool(verdict[0].item())
        return rem_out, equal_result


dividend_shape = (128, 256)
divisor_shape = (128, 256)
result_shape = (128, 256)


def get_inputs():
    return [torch.randn(dividend_shape)]


def get_init_inputs():
    return [dividend_shape, divisor_shape, result_shape]
