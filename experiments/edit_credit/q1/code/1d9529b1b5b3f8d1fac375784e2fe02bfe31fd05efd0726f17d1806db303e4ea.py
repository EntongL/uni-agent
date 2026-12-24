import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_tanh_bias_kernel(X, VECTOR, BIAS, OUT, VEC_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_ptr = X + row * VEC_SIZE
    v_ptr = VECTOR
    vals_x = tl.load(x_ptr + tl.arange(0, VEC_SIZE))
    vals_v = tl.load(v_ptr + tl.arange(0, VEC_SIZE))
    dot = tl.sum(vals_x * vals_v)
    nx = tl.sqrt(tl.sum(vals_x * vals_x))
    nv = tl.sqrt(tl.sum(vals_v * vals_v))
    cs = dot / (nx * nv)
    e2 = tl.exp(2 * cs)
    tanh_val = (e2 - 1) / (e2 + 1)
    bias = tl.load(BIAS)
    out = tanh_val + bias
    tl.store(OUT + row, out)


class ModelNew(nn.Module):
    def __init__(self, vector_size, bias_shape):
        super().__init__()
        self.vector_size = vector_size
        self.bias_shape = bias_shape
        self.vector = nn.Parameter(torch.randn(vector_size))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        _cosine_tanh_bias_kernel[(x.shape[0],)](x, self.vector, self.bias, out, self.vector_size)
        return out
