import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_tanh_bias_kernel(x_ptr, vector_ptr, bias_ptr, out_ptr,
                             vector_size: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, vector_size)
    x = tl.load(x_ptr + row * vector_size + cols)
    v = tl.load(vector_ptr + cols)
    x_norm = tl.sqrt(tl.sum(x * x, axis=0))
    v_norm = tl.sqrt(tl.sum(v * v, axis=0))
    cos_sim = tl.sum(x * v, axis=0) / (x_norm * v_norm)
    # tanh(z) = (e^{2z} - 1) / (e^{2z} + 1)
    e = tl.exp(2.0 * cos_sim)
    tanh_val = (e - 1.0) / (e + 1.0)
    bias = tl.load(bias_ptr)
    result = tanh_val + bias
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, vector_size, bias_shape):
        super().__init__()
        self.vector = nn.Parameter(torch.randn(vector_size))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.vector_size = vector_size

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        _cosine_tanh_bias_kernel[(x.shape[0],)](
            x, self.vector, self.bias, out,
            vector_size=self.vector_size,
        )
        return out
