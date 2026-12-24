import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_tanh_bias_kernel(X, V, B, Out, M,
                             N: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    v = tl.load(V + offs, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    vf = v.to(tl.float32)
    dot = tl.sum(xf * vf, axis=0)
    nx = tl.sqrt(tl.sum(xf * xf, axis=0))
    nv = tl.sqrt(tl.sum(vf * vf, axis=0))
    denom = nx * nv
    cos = dot / (denom + 1e-8)
    cos = tl.minimum(tl.maximum(cos, -1.0), 1.0)
    val = tl.math.tanh(cos)
    b = tl.load(B)
    val = val + b
    out = val.to(Out.dtype.element_ty)
    tl.store(Out + row, out)


class ModelNew(nn.Module):
    def __init__(self, vector_size, bias_shape):
        super().__init__()
        self.vector = nn.Parameter(torch.randn(vector_size))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M = x.shape[0]
        N = self.vector.shape[0]
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _cosine_tanh_bias_kernel[(M,)](
            x, self.vector, self.bias, out, M,
            N=N, BLOCK_N=BLOCK_N,
        )
        return out
