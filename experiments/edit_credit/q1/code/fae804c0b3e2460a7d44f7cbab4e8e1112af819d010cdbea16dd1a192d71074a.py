import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_addmm_scalar_kernel(X, W, B, OUT, M, N, K):
    pid = tl.program_id(0)
    m = pid // N
    n = pid % N
    acc = tl.zeros((), dtype=X.dtype.element_ty)
    for k in range(K):
        xv = tl.load(X + m * K + k)
        wv = tl.load(W + n * K + k)
        acc += tl.exp(xv) * wv
    bv = tl.load(B + n)
    acc += bv
    tl.store(OUT + m * N + n, acc)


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
        _exp_addmm_scalar_kernel[(M * N,)](x, self.weight, self.bias, out, M, N, K)
        return out
