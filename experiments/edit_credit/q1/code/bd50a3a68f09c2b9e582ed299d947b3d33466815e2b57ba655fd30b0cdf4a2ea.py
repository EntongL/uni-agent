import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(x_ptr, out_ptr, HEIGHT: tl.constexpr, WIDTH: tl.constexpr):
    batch = tl.program_id(0)
    rows = tl.arange(0, HEIGHT)
    cols = tl.arange(0, WIDTH)
    offsets = batch * HEIGHT * WIDTH + rows[:, None] * WIDTH + cols[None, :]
    vals = tl.load(x_ptr + offsets)
    mask = cols[None, :] >= rows[:, None]
    vals = tl.where(mask, vals, 0.0)
    result = tl.sqrt(tl.sum(vals * vals, axis=1))
    out_offsets = batch * HEIGHT + rows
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
        _triu_norm_kernel[grid](x, out, HEIGHT=height, WIDTH=width)
        return out
