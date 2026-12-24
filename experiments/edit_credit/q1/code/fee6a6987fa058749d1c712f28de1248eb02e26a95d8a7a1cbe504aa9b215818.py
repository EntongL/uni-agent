import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x1_ptr, w1_ptr, out1_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid
    col = tl.arange(0, BLOCK)
    a = tl.load(x1_ptr + col)
    b = tl.load(w1_ptr + row * BLOCK + col)
    tl.store(out1_ptr + row * BLOCK + col, (a != 0) | (b != 0))


@triton.jit
def _sub_kernel(x2_ptr, w2_ptr, out2_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid
    col = tl.arange(0, BLOCK)
    a = tl.load(x2_ptr + col)
    b = tl.load(w2_ptr + row * BLOCK + col)
    tl.store(out2_ptr + row * BLOCK + col, a - b)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        out1 = torch.empty((self.weight_1.shape[0], x1.numel()), dtype=x1.dtype, device=x1.device)
        out2 = torch.empty((self.weight_2.shape[0], x2.numel()), dtype=x2.dtype, device=x2.device)
        _logical_or_kernel[(self.weight_1.shape[0],)](x1, self.weight_1, out1, BLOCK=x1.numel())
        _sub_kernel[(self.weight_2.shape[0],)](x2, self.weight_2, out2, BLOCK=x2.numel())
        return out1, out2
