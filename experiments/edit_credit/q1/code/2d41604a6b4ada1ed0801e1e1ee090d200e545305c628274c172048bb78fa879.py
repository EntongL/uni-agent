import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(X, Y, Out, W, H, BLOCK: tl.constexpr):
    # X, Y: [batch, W, H]; logsoftmax along dim=1 (W)
    # pid indexes (batch, h) pair: total = batch * H
    # For row (b, h): base = b * W * H + h, stride along w = H
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    base = b * W * H + h

    # First pass: find max of x and y separately
    max_x = tl.full([1], float('-inf'), dtype=tl.float32)
    max_y = tl.full([1], float('-inf'), dtype=tl.float32)
    for w0 in range(0, W, BLOCK):
        offs = w0 + tl.arange(0, BLOCK)
        mask = offs < W
        x = tl.load(X + base + offs * H, mask=mask, other=float('-inf'))
        y = tl.load(Y + base + offs * H, mask=mask, other=float('-inf'))
        max_x = tl.maximum(max_x, tl.max(x))
        max_y = tl.maximum(max_y, tl.max(y))

    # Second pass: accumulate sum of exp
    sum_exp_x = tl.zeros([1], dtype=tl.float32)
    sum_exp_y = tl.zeros([1], dtype=tl.float32)
    for w0 in range(0, W, BLOCK):
        offs = w0 + tl.arange(0, BLOCK)
        mask = offs < W
        x = tl.load(X + base + offs * H, mask=mask, other=float('-inf'))
        y = tl.load(Y + base + offs * H, mask=mask, other=float('-inf'))
        sum_exp_x += tl.sum(tl.exp(x - max_x))
        sum_exp_y += tl.sum(tl.exp(y - max_y))

    log_sum_x = tl.log(sum_exp_x)
    log_sum_y = tl.log(sum_exp_y)

    # Third pass: compute elementwise equality
    for w0 in range(0, W, BLOCK):
        offs = w0 + tl.arange(0, BLOCK)
        mask = offs < W
        x = tl.load(X + base + offs * H, mask=mask, other=0.0)
        y = tl.load(Y + base + offs * H, mask=mask, other=0.0)
        ls_x = x - max_x - log_sum_x
        ls_y = y - max_y - log_sum_y
        result = (ls_x == ls_y)
        tl.store(Out + base + offs * H, result, mask=mask)


def _logsoftmax_eq(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    B, W, H = x.shape
    out = torch.empty((B, W, H), dtype=torch.bool, device=x.device)
    total_rows = B * H
    grid = (total_rows,)
    _logsoftmax_eq_kernel[grid](x, y, out, W, H, BLOCK=256)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _logsoftmax_eq(x, y)
