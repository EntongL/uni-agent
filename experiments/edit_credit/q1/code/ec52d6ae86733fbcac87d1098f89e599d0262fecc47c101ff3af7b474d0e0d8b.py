import torch
import triton
import triton.language as tl


@triton.jit
def _pow_where_isinf_kernel(X, Y, n_elements, exponent, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # Apply power operation: torch.pow(x, exponent)
    r = tl.math.pow(x, exponent)
    # Check for infinite values and replace with 0:
    # torch.where(torch.isinf(r), torch.full_like(r, 0), r)
    inf_mask = tl.math.isinf(r)
    r = tl.where(inf_mask, 0.0, r)
    tl.store(Y + offsets, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, exponent):
        super().__init__()
        self.exponent = exponent

    def forward(self, x):
        x_in = x.contiguous()
        y = torch.empty_like(x_in)
        n_elements = x_in.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_where_isinf_kernel[grid](x_in, y, n_elements, self.exponent, BLOCK_SIZE=BLOCK_SIZE)
        return y
