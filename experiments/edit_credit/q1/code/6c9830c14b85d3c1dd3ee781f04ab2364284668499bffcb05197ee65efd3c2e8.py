import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(x_ptr, y_ptr, out_ptr, width, height, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    batch = row // width
    r = row % width
    base = batch * width * height
    col = tl.arange(0, BLOCK)
    mask = col < height
    x = tl.load(x_ptr + base + r * height + col, mask=mask, other=float('-inf'))
    y = tl.load(y_ptr + base + r * height + col, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    y_max = tl.max(y, axis=0)
    x_exp = tl.exp(x - x_max)
    y_exp = tl.exp(y - y_max)
    x_sum = tl.sum(x_exp, axis=0)
    y_sum = tl.sum(y_exp, axis=0)
    x_log = tl.log(x_exp) - tl.log(x_sum)
    y_log = tl.log(y_exp) - tl.log(y_sum)
    result = (x_log == y_log)
    tl.store(out_ptr + base + r * height + col, result, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        batch_size, width, height = x.shape
        BLOCK = _next_pow2(height)
        grid = (batch_size * width,)
        _logsoftmax_eq_kernel[grid](x, y, out, width, height, BLOCK=BLOCK)
        return out
