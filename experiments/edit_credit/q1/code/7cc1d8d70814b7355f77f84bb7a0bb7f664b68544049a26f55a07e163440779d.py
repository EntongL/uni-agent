import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(x_ptr, y_ptr, out_ptr, width, height, BLOCK: tl.constexpr):
    # each program handles one row of one batch element
    pid = tl.program_id(0)
    row = pid  # row index over batch*width
    offs = tl.arange(0, BLOCK)
    mask = offs < height
    x = tl.load(x_ptr + row * height + offs, mask=mask, other=float('-inf'))
    y = tl.load(y_ptr + row * height + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    y_max = tl.max(y, axis=0)
    x_shift = x - x_max
    y_shift = y - y_max
    x_exp = tl.exp(x_shift)
    y_exp = tl.exp(y_shift)
    x_log = x_shift - tl.log(tl.sum(x_exp, axis=0))
    y_log = y_shift - tl.log(tl.sum(y_exp, axis=0))
    result = (x_log == y_log)
    tl.store(out_ptr + row * height + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        batch, width, height = x.shape
        grid = (batch * width,)
        _logsoftmax_eq_kernel[grid](x, y, out, width, height, BLOCK=512)
        return out
