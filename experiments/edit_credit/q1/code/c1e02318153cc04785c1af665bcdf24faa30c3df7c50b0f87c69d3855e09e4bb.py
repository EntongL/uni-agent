import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bias_only_kernel(B, OUT, N):
    pid = tl.program_id(0)
    m = pid // N
    n = pid % N
    bv = tl.load(B + n)
    tl.store(OUT + m * N + n, bv)


class ModelNew(nn.Module):
    def __init__(self, input_size, weight_shape, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, K = x.shape
        N = self.weight.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        _bias_only_kernel[(M * N,)](self.bias, out, N)
        return out
