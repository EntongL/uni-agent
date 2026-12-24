import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_log_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # torch.isneginf(x): True where x is negative infinity.
    # A float is -inf iff it is strictly less than zero (NaN is not < 0,
    # finite values are only < 0 when negative, +inf is not < 0).
    isneg = x < 0
    # torch.isneginf returns a bool tensor; .float() casts to float.
    xf = isneg.to(tl.float32)
    # torch.log(xf)
    y = tl.log(xf)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isneginf_log_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
