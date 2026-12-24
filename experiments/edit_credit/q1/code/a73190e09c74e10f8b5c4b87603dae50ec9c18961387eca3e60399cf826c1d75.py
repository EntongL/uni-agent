import torch
import triton
import triton.language as tl


@triton.jit
def _neg_nan_to_num_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # torch.neg(x)
    nx = -x
    # torch.nan_to_num(nx) default: nan->0.0, +inf->finfo.max, -inf->finfo.min
    MAX_F32 = 3.4028234663852886e+38
    MIN_F32 = -3.4028234663852886e+38
    is_nan = (nx != nx)
    is_pos_inf = (nx == float("inf"))
    is_neg_inf = (nx == float("-inf"))
    res = tl.where(is_nan, 0.0, nx)
    res = tl.where(is_pos_inf, MAX_F32, res)
    res = tl.where(is_neg_inf, MIN_F32, res)
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_nan_to_num_kernel[grid](x, y, n_elements, BLOCK_SIZE)
        return y
