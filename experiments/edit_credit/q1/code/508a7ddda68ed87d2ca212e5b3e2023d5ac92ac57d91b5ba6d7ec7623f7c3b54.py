import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _row_any_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    any_val = tl.max(tl.where(vals != 0, 1.0, 0.0), axis=0)
    tl.store(out_ptr + row, any_val)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        N = self.in_features
        any_out = torch.empty((B, 1), device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(N)
        _row_any_kernel[(B,)](x, any_out, N, BLOCK=BLOCK)
        x = F.gelu(any_out + self.bias)
        return x
