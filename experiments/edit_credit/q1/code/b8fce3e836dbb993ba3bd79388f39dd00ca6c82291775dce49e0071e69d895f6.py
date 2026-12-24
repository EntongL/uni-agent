import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_tanh_bias_kernel(x_ptr, vector_ptr, bias_ptr, out_ptr,
                             vector_size, eps):
    row = tl.program_id(0)
    cols = tl.arange(0, 32)
    mask = cols < vector_size
    x = tl.load(x_ptr + row * vector_size + cols, mask=mask, other=0.0)
    v = tl.load(vector_ptr + cols, mask=mask, other=0.0)
    dot = tl.sum(x * v)
    x_norm = tl.sqrt(tl.sum(x * x) + eps)
    v_norm = tl.sqrt(tl.sum(v * v) + eps)
    cos = dot / (x_norm * v_norm)
    # tanh via exp
    t = tl.exp(2.0 * cos)
    tanh_val = (t - 1.0) / (t + 1.0)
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
        grid = (x.shape[0],)
        _cosine_tanh_bias_kernel[grid](
            x, self.vector, self.bias, out,
            self.vector_size, 1e-8,
        )
        return out
