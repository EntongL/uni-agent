import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(X, Y, Out, B, W, H, BLOCK: tl.constexpr):
    # X, Y, Out are 3D: [B, W, H]; log_softmax over dim=1 (W)
    pid = tl.program_id(0)
    h = pid % H
    b = pid // H
    base = b * W * H + h
    offs = tl.arange(0, BLOCK)
    mask = offs < W
    # element (b, w, h) is at b*W*H + w*H + h
    ptr = base + offs * H
    x = tl.load(X + ptr, mask=mask, other=float('-inf'))
    y = tl.load(Y + ptr, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    y_max = tl.max(y, axis=0)
    x_exp = tl.exp(x - x_max)
    y_exp = tl.exp(y - y_max)
    x_log = tl.log(x_exp / tl.sum(x_exp, axis=0))
    y_log = tl.log(y_exp / tl.sum(y_exp, axis=0))
    eq = (x_log == y_log)
    tl.store(Out + ptr, eq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        B, W, H = x.shape
        BLOCK = triton.next_power_of_2(W)
        grid = (B * H,)
        _logsoftmax_eq_kernel[grid](x, y, out, B, W, H, BLOCK=BLOCK)
        return out
