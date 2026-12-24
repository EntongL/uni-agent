import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_tanh_bias_kernel(
    x_ptr, v_ptr, bias_ptr, out_ptr,
    M, N,
    EPS,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # x[pid, :N] and vector[:N]
    x_row = tl.load(x_ptr + pid * N + offs, mask=mask, other=0.0)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)

    dot = tl.sum(x_row * v)
    nx = tl.sqrt(tl.sum(x_row * x_row))
    nv = tl.sqrt(tl.sum(v * v))

    denom = nx * nv
    # match torch.cosine_similarity: 0 when either norm is below EPS
    cos = tl.where(denom > EPS, dot / denom, 0.0)

    tanh_val = tl.math.tanh(cos)
    bias = tl.load(bias_ptr)
    res = tanh_val + bias

    tl.store(out_ptr + pid, res)


class ModelNew(nn.Module):
    def __init__(self, vector_size, bias_shape):
        super().__init__()
        self.vector = nn.Parameter(torch.randn(vector_size))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.N = vector_size
        self.EPS = 1e-8

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self.N
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cosine_tanh_bias_kernel[(M,)](
            x, self.vector, self.bias, out,
            M, N,
            self.EPS,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
