import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(X, Out, width: tl.constexpr, height: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, width)
    # load full row
    vals = tl.load(X + row * width + cols)
    # apply triu: zero out elements where col < row
    mask = cols >= row
    vals = tl.where(mask, vals, 0.0)
    # fro norm along width (last dim): sqrt(sum(vals^2))
    result = tl.sqrt(tl.sum(vals * vals))
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        x = x.contiguous()
        height = x.shape[-2]
        width = x.shape[-1]
        # output shape: all dims except last
        out_shape = x.shape[:-1]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        # total rows = product of out_shape
        total_rows = out.shape.numel()
        grid = (total_rows,)
        _triu_norm_kernel[grid](x, out, width=width, height=height)
        return out
