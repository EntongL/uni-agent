import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(x_ptr, y_ptr, out_ptr, X, Y,
                             BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_val = tl.load(x_ptr + row)
    y_idx = tl.arange(0, BLOCK_SIZE)
    mask = y_idx < Y
    y_val = tl.load(y_ptr + y_idx, mask=mask)
    combined = x_val + y_val
    sig = tl.sigmoid(combined)
    out_ptr = out_ptr + row * Y + y_idx
    tl.store(out_ptr, sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        X = x.shape[0]
        Y = y.shape[0]
        out = torch.empty((X, Y), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(Y)
        grid = (X,)
        _meshgrid_sigmoid_kernel[grid](x, y, out, X, Y, BLOCK_SIZE=BLOCK_SIZE)
        return out
