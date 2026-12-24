import torch
import triton
import triton.language as tl


# Fused single-launch Triton kernel. Each program tiles a chunk of the flat
# dividend/divisor/result tensors:
#  - computes the float remainder r = a - floor(a / b) * b (== torch.remainder)
#    and stores it into the returned 2-D tensor;
#  - checks elementwise equality against the reference result tensor
#    (mirroring torch.equal) and folds a per-program 0/1 into a tiny buffer.
# forward reduces that tiny buffer with a single .min() to obtain the scalar
# equality verdict (no eager elementwise comparison in the hot path).
@triton.jit
def _rem_eq_kernel(dividend_ptr, divisor_ptr, result_ptr, rem_out_ptr, eq_out_ptr,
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
    tl.store(eq_out_ptr + pid, tl.min(eq))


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
        eq_out = torch.empty((nprog,), device=dividend.device)

        _rem_eq_kernel[(nprog,)](
            dividend, divisor, result, rem_out, eq_out, n, BLOCK_SIZE=BLOCK_SIZE)

        equal_result = bool(eq_out.min().item())
        return rem_out, equal_result


dividend_shape = (128, 256)
divisor_shape = (128, 256)
result_shape = (128, 256)


def get_inputs():
    return [torch.randn(dividend_shape)]


def get_init_inputs():
    return [dividend_shape, divisor_shape, result_shape]
