import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, OUT, HEIGHT: tl.constexpr, WIDTH: tl.constexpr, BLOCK_H: tl.constexpr):
    # X shape: [batch, height, width]; softmax along dim=1 (height)
    # each program handles one (batch, width) column
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)
    rows = tl.arange(0, BLOCK_H)
    ptr = X + pid_b * HEIGHT * WIDTH + rows * WIDTH + pid_w
    vals = tl.load(ptr)
    vals = vals - tl.max(vals)
    exp_vals = tl.exp(vals)
    softmax_vals = exp_vals / tl.sum(exp_vals)
    out_vals = tl.sigmoid(softmax_vals)
    out_ptr = OUT + pid_b * HEIGHT * WIDTH + rows * WIDTH + pid_w
    tl.store(out_ptr, out_vals)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        batch, height, width = x.shape
        grid = (batch, width)
        _softmax_sigmoid_kernel[grid](x, out, height, width, BLOCK_H=height)
        return out
