import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    m = tl.arange(0, BLOCK_SIZE)
    offs = pid * BLOCK_SIZE + m
    row = offs // N
    col = offs % N
    base = row * (2 * N)
    a_ptr = x_ptr + base + col
    b_ptr = a_ptr + N
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)
    res = a * tl.sigmoid(b)
    tl.store(out_ptr + offs, res)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        N = self.out_features
        M = x.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 64
        total = M * N
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _glu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
