import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ri_tan_2d(x_ptr, y_ptr, R, C, OUT_R):
    i = tl.program_id(0)
    r = tl.program_id(1)
    j = tl.program_id(2)
    src_row = i // R
    val = tl.load(x_ptr + src_row * C + j)
    out_row = i * R + r
    tl.store(y_ptr + out_row * C + j, tl.tan(val))


@triton.jit
def _ri_tan_1d(x_ptr, y_ptr, R, OUT_N):
    i = tl.program_id(0)
    r = tl.program_id(1)
    src_idx = i // R
    val = tl.load(x_ptr + src_idx)
    out_idx = i * R + r
    tl.store(y_ptr + out_idx, tl.tan(val))


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        R = self.repeat_interleave_values
        dim = self.repeat_interleave_dim
        dev = x.device
        if x.dim() == 1:
            N = x.numel()
            out = torch.empty((N * R,), device=dev, dtype=x.dtype)
            grid = (N, R)
            _ri_tan_1d[grid](x, out, R, N * R, num_warps=1)
        else:
            x2 = x.contiguous()
            N, C = x2.shape
            OUT_R = N * R
            out = torch.empty((OUT_R, C), device=dev, dtype=x2.dtype)
            grid = (N, R, C)
            _ri_tan_2d[grid](x2, out, R, C, OUT_R, num_warps=1)
        return out
