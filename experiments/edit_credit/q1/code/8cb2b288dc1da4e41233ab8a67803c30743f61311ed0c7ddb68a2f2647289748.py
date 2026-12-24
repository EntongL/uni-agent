import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_sqrt_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid = pid_m * tl.num_programs(1) + pid_n
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # sqrt(sigmoid(x)); tl.sigmoid maps to the fused NPU sigmoid unit
    # instead of a separate exp + divide.
    res = tl.sqrt(tl.sigmoid(x))
    tl.store(Y + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        if x.dim() == 1:
            x_rows = x.shape[0]
            x_cols = 1
        else:
            x_rows = x.shape[0]
            x_cols = x.numel() // x_rows
        grid = (x_rows, x_cols)
        _sigmoid_sqrt_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
