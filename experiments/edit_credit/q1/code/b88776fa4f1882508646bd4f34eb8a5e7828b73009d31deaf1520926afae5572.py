import torch
import triton
import triton.language as tl


@triton.jit
def _neg_nan_to_num_kernel(X, Y, n_elements, dtype_max, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    neg = -x

    # torch.nan_to_num defaults: nan -> 0.0, posinf -> dtype max, neginf -> -dtype max.
    # The posinf/neginf defaults are dtype-dependent (e.g. float32 -> +/-3.4028235e+38),
    # so infinities must be clamped to the finite dtype max, not preserved.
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
        # Largest finite value representable in the element dtype, matching the
        # dtype-dependent posinf/neginf defaults of torch.nan_to_num.
        dtype_max = float(torch.finfo(x.dtype).max)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_nan_to_num_kernel[grid](x, out, n_elements, dtype_max, BLOCK_SIZE=BLOCK_SIZE)
        return out
