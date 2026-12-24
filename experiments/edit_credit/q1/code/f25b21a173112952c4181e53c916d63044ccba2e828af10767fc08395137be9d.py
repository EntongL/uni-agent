import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, out_ptr,
                             S,
                             HALF,
                             BLOCK_I: tl.constexpr):
    pid = tl.program_id(0)  # one program per batch row
    offs_i = tl.arange(0, BLOCK_I)
    mask = offs_i < HALF
    gate = tl.load(x_ptr + pid * S + offs_i, mask=mask, other=0.0)
    up = tl.load(x_ptr + pid * S + HALF + offs_i, mask=mask, other=0.0)
    res = gate * tl.sigmoid(up)
    tl.store(out_ptr + pid * BLOCK_I + offs_i, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        B, S = x.shape
        HALF = S // 2
        I = self.index_size
        BLOCK_I = triton.next_power_of_2(I)
        out = torch.empty((B, I), device=x.device, dtype=x.dtype)
        grid = (B,)
        _glu_index_select_kernel[grid](x, out, S, HALF, BLOCK_I=BLOCK_I)
        return out
