import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_ge_kernel(X, Y, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(X + idx, mask=mask)
        e = tl.math.erf(x)
        res = tl.where(e >= 0.0, 1.0, 0.0)
        tl.store(Y + idx, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        n = x.numel()
        x_flat = x.reshape(-1)
        y_flat = y.reshape(-1)
        BLOCK = 1024
        grid = (256,)
        _erf_ge_kernel[grid](x_flat, y_flat, n, BLOCK=BLOCK, num_warps=4)
        return y
