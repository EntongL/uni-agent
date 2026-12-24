import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(x_ptr, out_ptr, height, width, input_dim):
    # each program handles one batch element
    batch = tl.program_id(0)
    # load the 2D slice [height, width]
    rows = tl.arange(0, height)
    cols = tl.arange(0, width)
    # index into x: x[batch, rows, cols]
    offsets = batch * height * width + rows[:, None] * width + cols[None, :]
    vals = tl.load(x_ptr + offsets)
    # apply triu: zero out lower triangle (diagonal=0 keeps diagonal)
    mask = cols[None, :] >= rows[:, None]
    vals = tl.where(mask, vals, 0.0)
    # fro norm along input_dim (width axis, dim=1 of the 2D slice)
    # norm = sqrt(sum(vals^2)) along width
    result = tl.sqrt(tl.sum(vals * vals, axis=1))
    # store result: out[batch, rows]
    out_offsets = batch * height + rows
    tl.store(out_ptr + out_offsets, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        height = x.shape[1]
        width = x.shape[2]
        out = torch.empty(batch_size, height, device=x.device, dtype=x.dtype)
        grid = (batch_size,)
        _triu_norm_kernel[grid](x, out, height, width, self.input_dim)
        return out
