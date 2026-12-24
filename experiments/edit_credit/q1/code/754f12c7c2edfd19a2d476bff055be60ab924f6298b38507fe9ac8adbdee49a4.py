import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_kernel(
    dividend_ptr,
    divisor_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(dividend_ptr + offsets, mask=mask)
    b = tl.load(divisor_ptr + offsets, mask=mask)
    q = tl.fdiv(a, b, ieee_rounding=True)
    r = a - q * b
    tl.store(out_ptr + offsets, r, mask=mask)


@triton.jit
def _equal_all_kernel(
    x_ptr,
    result_ptr,
    flag_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    xv = tl.load(x_ptr + offsets, mask=mask)
    rv = tl.load(result_ptr + offsets, mask=mask)
    neq = ((xv != rv) & mask).to(tl.int32)
    tl.store(flag_ptr + pid, tl.sum(neq, 0))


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
        shape = dividend.shape
        numel = dividend.numel()

        x_out = torch.empty(shape, dtype=dividend.dtype, device=dividend.device)
        rdiv = triton.cdiv(numel, 1024)
        _remainder_kernel[(rdiv,)](dividend, divisor, x_out, numel, BLOCK_SIZE=1024)

        eblock = 1024
        nprog = triton.cdiv(numel, eblock)
        neq = torch.empty((nprog,), dtype=torch.int32, device=dividend.device)
        _equal_all_kernel[(nprog,)](x_out, result, neq, numel, BLOCK_SIZE=eblock)
        flag_sum = int(neq.sum().item())

        if flag_sum == 0:
            eq = x_out
        else:
            eq = torch.empty(shape, dtype=dividend.dtype, device=dividend.device)
            for k in range(nprog):
                base = k * eblock
                for i in range(eblock):
                    if base + i < numel:
                        eq[base + i] = x_out[base + i]

        return x_out, eq


dividend_shape = (128, 256)
divisor_shape = (128, 256)
result_shape = (128, 256)


def get_inputs():
    return [torch.randn(dividend_shape)]


def get_init_inputs():
    return [dividend_shape, divisor_shape, result_shape]
