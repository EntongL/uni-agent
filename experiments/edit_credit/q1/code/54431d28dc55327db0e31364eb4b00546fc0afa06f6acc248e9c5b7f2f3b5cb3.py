import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    block_start = pid * BLOCK_SIZE
    for off in range(block_start, n_elements, npg * BLOCK_SIZE):
        mask = off < n_elements
        x = tl.load(x_ptr + off, mask=mask)
        ax = tl.abs(x)
        # |x| >= 0.5: log1p(x) = log(x) + log1p(1/x)  (1/x in (-1, 0.5], stable)
        # |x| < 0.5 : log1p(x) = x - x^2/2 + x^3/3 - x^4/4 + x^5/5  (|x|<1)
        y = tl.where(
            ax >= 0.5,
            tl.log(x) + tl.log(1.0 + 1.0 / x),
            x * (1.0 + x * (-0.5 + x * (0.3333333333333333 + x * (-0.25 + x * 0.2)))),
        )
        tl.store(out_ptr + off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n_elements = x.numel()
        if n_elements == 0:
            return torch.empty_like(x)
        x_flat = x.reshape(-1)
        log1p_flat = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (256,)
        _log1p_kernel[grid](x_flat, log1p_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return torch.cos(log1p_flat).reshape(x.shape)
