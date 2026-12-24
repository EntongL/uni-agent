import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_tanh_bias_kernel(
    x_ptr,
    vector_ptr,
    bias_ptr,
    out_ptr,
    K,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K

    x = tl.load(x_ptr + row * K + offs, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(vector_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    dot = tl.sum(x * v, axis=0)
    nx = tl.sqrt(tl.sum(x * x, axis=0))
    nv = tl.sqrt(tl.sum(v * v, axis=0))

    denom = nx * nv
    denom = tl.where(denom == 0.0, 1.0, denom)
    cos = dot / denom

    val = tl.math.tanh(cos)
    bias = tl.load(bias_ptr)
    val = val + bias

    tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self, vector_size, bias_shape):
        super().__init__()
        self.vector = nn.Parameter(torch.randn(vector_size))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, K = x.shape
        out = torch.empty((B,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _cosine_tanh_bias_kernel[(B,)](
            x,
            self.vector,
            self.bias,
            out,
            K,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
