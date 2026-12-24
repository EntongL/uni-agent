import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, OUT, HEIGHT, WIDTH: tl.constexpr, BLOCK_W: tl.constexpr):
    row_idx = tl.arange(0, BLOCK_W)
    cols = row_idx  # dim=1 is the width dimension
    # X shape: [batch, height, width]; softmax along dim=1 (width)
    # each program handles one (batch, height) row
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    ptr = X + pid_b * HEIGHT * WIDTH + pid_h * WIDTH + cols
    vals = tl.load(ptr)
    vals = vals - tl.max(vals)
    exp_vals = tl.exp(vals)
    softmax_vals = exp_vals / tl.sum(exp_vals)
    # sigmoid
    out_vals = tl.sigmoid(softmax_vals)
    out_ptr = OUT + pid_b * HEIGHT * WIDTH + pid_h * WIDTH + cols
    tl.store(out_ptr, out_vals)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        batch, height, width = x.shape
        grid = (batch, height)
        _softmax_sigmoid_kernel[grid](x, out, height, width, BLOCK_W=width)
        return out
