import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_eq_kernel(x_ptr, y_ptr, out_ptr, width, height, BLOCK: tl.constexpr):
    # Each program handles one (batch, row) pair. row index = pid.
    pid = tl.program_id(0)
    row = pid // height
    col = pid % height
    base = row * width * height + col * width
    offs = tl.arange(0, BLOCK)
    mask = offs < width
    x = tl.load(x_ptr + base + offs, mask=mask, other=float('-inf'))
    y = tl.load(y_ptr + base + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    y_max = tl.max(y, axis=0)
    x_shift = x - x_max
    y_shift = y - y_max
    x_exp = tl.exp(x_shift)
    y_exp = tl.exp(y_shift)
    x_log = x_shift - tl.log(tl.sum(x_exp, axis=0))
    y_log = y_shift - tl.log(tl.sum(y_exp, axis=0))
    result = (x_log == y_log)
    tl.store(out_ptr + base + offs, result, mask=mask)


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
        grid = (batch_size * height,)
        BLOCK = _next_pow2(width)
        _log_softmax_eq_kernel[grid](x, y, out, width, height, BLOCK=BLOCK)
        return out
