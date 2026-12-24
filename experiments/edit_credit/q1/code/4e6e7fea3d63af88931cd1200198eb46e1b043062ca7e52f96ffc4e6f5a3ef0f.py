import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_rowsum_kernel(x_ptr, out_ptr, S, I,
                       BLOCK_S: tl.constexpr,
                       BLOCK_I: tl.constexpr):
    pid = tl.program_id(0)
    offs_k = pid * 1 + tl.arange(0, 1)  # single batch row
    offs_s = tl.arange(0, BLOCK_S)
    x = tl.load(x_ptr + offs_k * S + offs_s)
    s = tl.sum(x * tl.sigmoid(x), 1)  # [1]
    offs_i = tl.arange(0, BLOCK_I)
    out = s[:, None] + tl.zeros((1, BLOCK_I), dtype=x.dtype)
    tl.store(out_ptr + offs_k * I + offs_i, out)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        B, S = x.shape
        I = self.index_size
        out = torch.empty((B, I), device=x.device, dtype=x.dtype)
        BLOCK_I = triton.next_power_of_2(I)
        grid = (B,)
        _glu_rowsum_kernel[grid](x, out, S, I,
                                 BLOCK_S=S, BLOCK_I=BLOCK_I)
        return out
