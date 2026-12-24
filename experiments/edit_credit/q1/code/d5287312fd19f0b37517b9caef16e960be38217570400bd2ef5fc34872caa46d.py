import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    block_start = pid * BLOCK_SIZE
    for off in range(block_start, n_elements, npg * BLOCK_SIZE):
        mask = off < n_elements
        x = tl.load(x_ptr + off, mask=mask)
        ax = tl.abs(x)
        # Stable log1p: |x| >= 0.5 -> log(x) + log1p(1/x); else Taylor series (|x|<1).
        lp = tl.where(
            ax >= 0.5,
            tl.log(x) + tl.log(1.0 + 1.0 / x),
            x * (1.0 + x * (-0.5 + x * (0.3333333333333333 + x * (-0.25 + x * 0.2)))),
        )
        y = tl.cos(lp)
        tl.store(out_ptr + off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n_elements = x.numel()
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        if n_elements == 0:
            return out
        x_flat = x.view(-1)
        out_flat = out.view(-1)
        BLOCK_SIZE = 1024
        grid = (256,)
        _log1p_cos_kernel[grid](x_flat, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
