import torch
import triton
import triton.language as tl


@triton.jit
def _pow_where_isinf_kernel(X_ptr, Y_ptr, exponent, N_ELEMENTS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N_ELEMENTS
    x = tl.load(X_ptr + offsets, mask=mask)
    # compute pow
    res = tl.math.pow(x, exponent)
    # replace inf with 0
    is_inf = tl.math.isinf(res)
    res = tl.where(is_inf, 0.0, res)
    tl.store(Y_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, exponent):
        super().__init__()
        self.exponent = exponent

    def forward(self, x):
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow_where_isinf_kernel[grid](x, y, self.exponent, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
