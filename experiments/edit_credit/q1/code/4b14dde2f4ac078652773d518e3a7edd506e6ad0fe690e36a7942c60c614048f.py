import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_tanh_bias_kernel(x_ptr, vector_ptr, bias_ptr, out_ptr,
                             vector_size, batch_size,
                             BLOCK_V: tl.constexpr, BLOCK_B: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one row (batch element)
    row = pid
    if row < batch_size:
        offs_v = tl.arange(0, BLOCK_V)
        mask_v = offs_v < vector_size
        x = tl.load(x_ptr + row * vector_size + offs_v, mask=mask_v, other=0.0)
        v = tl.load(vector_ptr + offs_v, mask=mask_v, other=0.0)
        dot = tl.sum(x * v)
        x_norm = tl.sqrt(tl.sum(x * x))
        v_norm = tl.sqrt(tl.sum(v * v))
        cos_sim = dot / (x_norm * v_norm + 1e-12)
        # tanh
        result = tl.math.tanh(cos_sim)
        bias = tl.load(bias_ptr)
        result = result + bias
        tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, vector_size, bias_shape):
        super().__init__()
        self.vector = nn.Parameter(torch.randn(vector_size))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.vector_size = vector_size

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        batch_size = x.shape[0]
        BLOCK_V = 16
        grid = (batch_size,)
        _cosine_tanh_bias_kernel[grid](
            x, self.vector, self.bias, out,
            self.vector_size, batch_size,
            BLOCK_V=BLOCK_V, BLOCK_B=1,
        )
        return out
