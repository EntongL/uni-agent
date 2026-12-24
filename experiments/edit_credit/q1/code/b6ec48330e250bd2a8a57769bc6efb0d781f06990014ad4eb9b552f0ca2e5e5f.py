import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_tanh_bias_kernel(x_ptr, vector_ptr, bias_ptr, out_ptr,
                             vector_size, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < vector_size
    x = tl.load(x_ptr + row * vector_size + offs, mask=mask, other=0.0)
    v = tl.load(vector_ptr + offs, mask=mask, other=0.0)
    dot = tl.sum(x * v)
    x_norm = tl.sqrt(tl.sum(x * x))
    v_norm = tl.sqrt(tl.sum(v * v))
    cos = dot / (x_norm * v_norm)
    # tanh via exp
    exp_term = tl.exp(2.0 * cos)
    tanh_val = (exp_term - 1.0) / (exp_term + 1.0)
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
        BLOCK = 16
        _cosine_tanh_bias_kernel[(x.shape[0],)](
            x, self.vector, self.bias, out, self.vector_size,
            BLOCK=BLOCK,
        )
        return out
