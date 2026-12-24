import torch
import triton
import torch.nn as nn
import triton.language as tl


@triton.jit
def _k(Xf, Out, OFF, ROW, DIM1: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, DIM1)
    a = tl.load(Xf + r * ROW + c)
    b = tl.load(Xf + r * ROW + OFF + c)
    tl.store(Out + r * DIM1 + c, (a != 0) | (b != 0))


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.input_dim1 = input_dim1
    def forward(self, x):
        xf = x.reshape(x.shape[0], -1)
        out = torch.empty(x.shape[0], self.input_dim1, dtype=torch.bool, device=x.device)
        _k[(x.shape[0],)](xf, out, self.input_dim1, xf.shape[1], self.input_dim1)
        return out
