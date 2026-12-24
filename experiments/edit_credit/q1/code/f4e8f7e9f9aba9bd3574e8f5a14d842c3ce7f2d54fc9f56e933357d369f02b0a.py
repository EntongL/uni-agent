import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_tanh_bias_kernel(x_ptr, vector_ptr, bias_ptr, out_ptr,
                             N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + pid * N + offs, mask=mask, other=0.0)
    v = tl.load(vector_ptr + offs, mask=mask, other=0.0)

    dot = tl.sum(x * v)
    norm_x = tl.sqrt(tl.sum(x * x))
    norm_v = tl.sqrt(tl.sum(v * v))

    cos = dot / (norm_x * norm_v + 1e-8)
    e = tl.exp(2.0 * cos)
    y = (e - 1.0) / (e + 1.0)

    bias = tl.load(bias_ptr)
    out = y + bias
    tl.store(out_ptr + pid, out)


class ModelNew(nn.Module):
    def __init__(self, vector_size, bias_shape):
        super().__init__()
        self.vector = nn.Parameter(torch.randn(vector_size))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.vector_size = vector_size

    def forward(self, x):
        x = x.contiguous()
        N = self.vector_size
        out = torch.empty((x.shape[0],), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cosine_tanh_bias_kernel[(x.shape[0],)](
            x, self.vector, self.bias, out, N, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
