import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_tanh_bias_kernel(x_ptr, vector_ptr, bias_ptr, out_ptr,
                             vector_size, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * vector_size
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < vector_size

    xv = tl.load(base + offs, mask=mask, other=0.0)
    vv = tl.load(vector_ptr + offs, mask=mask, other=0.0)

    dot = tl.sum(xv * vv)
    xnorm = tl.sqrt(tl.sum(xv * xv))
    vnorm = tl.sqrt(tl.sum(vv * vv))

    denom = xnorm * vnorm
    denom = tl.where(denom > 0.0, denom, 1.0)
    cos = dot / denom

    # tanh(cos) = (e^{2c} - 1) / (e^{2c} + 1), computed via tl.exp
    c2 = 2.0 * cos
    e = tl.exp(c2)
    tanh_val = (e - 1.0) / (e + 1.0)

    val = tanh_val + tl.load(bias_ptr)
    tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self, vector_size, bias_shape):
        super().__init__()
        self.vector_size = vector_size
        self.vector = nn.Parameter(torch.randn(vector_size))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        out = torch.empty((batch,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(self.vector_size)
        _cosine_tanh_bias_kernel[(batch,)](
            x, self.vector, self.bias, out,
            self.vector_size, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
