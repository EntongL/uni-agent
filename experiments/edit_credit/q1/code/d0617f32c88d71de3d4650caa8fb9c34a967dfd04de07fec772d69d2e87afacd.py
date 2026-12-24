import torch
import triton
import triton.language as tl


# Largest finite value representable in each floating dtype. These are the
# dtype-dependent posinf/neginf defaults of torch.nan_to_num (e.g. float32 ->
# +/-3.4028235e+38). Stored as plain Python floats so no torch op is invoked.
_DTYPE_MAX = {
    torch.float16: 65504.0,
    torch.bfloat16: 3.3895313892515355e+38,
    torch.float32: 3.4028234663852886e+38,
    torch.float64: 1.7976931348623157e+308,
}


@triton.jit
def _neg_nan_to_num_kernel(X, Y, n_elements, dtype_max, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    neg = -x

    # torch.nan_to_num defaults: nan -> 0.0, posinf -> dtype max, neginf -> -dtype max.
    # The posinf/neginf defaults are dtype-dependent, so infinities must be clamped
    # to the finite dtype max, not preserved.
    is_nan = neg != neg
    is_posinf = neg == float("inf")
    is_neginf = neg == float("-inf")

    out = tl.where(is_nan, tl.cast(0.0, neg.dtype), neg)
    out = tl.where(is_posinf, tl.cast(dtype_max, neg.dtype), out)
    out = tl.where(is_neginf, tl.cast(-dtype_max, neg.dtype), out)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        dtype_max = _DTYPE_MAX.get(x.dtype, 3.4028234663852886e+38)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_nan_to_num_kernel[grid](x, out, n_elements, dtype_max, BLOCK_SIZE=BLOCK_SIZE)
        return out
