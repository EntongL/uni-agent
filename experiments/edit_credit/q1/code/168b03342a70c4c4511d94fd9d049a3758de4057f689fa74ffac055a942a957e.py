import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_tanh_bias_kernel(X, W, B, Out,
                             N,
                             BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(x * w, axis=0)
    nx = tl.sqrt(tl.sum(x * x, axis=0))
    nw = tl.sqrt(tl.sum(w * w, axis=0))
    denom = nx * nw
    cos = dot / denom
    e = tl.exp(2.0 * cos)
    tanh_val = (e - 1.0) / (e + 1.0)
    val = tanh_val + tl.load(B + 0)
    tl.store(Out + row, val)


class ModelNew(nn.Module):
    def __init__(self, vector_size, bias_shape):
        super().__init__()
        self.vector = nn.Parameter(torch.randn(vector_size))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.vector_size = vector_size

    def forward(self, x):
        x = x.contiguous()
        N = self.vector_size
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cosine_tanh_bias_kernel[(x.shape[0],)](
            x, self.vector, self.bias, out,
            N, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
