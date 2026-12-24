import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_tanh_bias_kernel(x_ptr, v_ptr, b_ptr, out_ptr, N, eps, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(x_ptr + pid * N + offs, mask=mask)
    vv = tl.load(v_ptr + offs, mask=mask)
    x_norm = tl.sqrt(tl.sum(xv * xv, 0) + eps)
    v_norm = tl.sqrt(tl.sum(vv * vv, 0) + eps)
    cos = tl.sum(xv * vv, 0) / (x_norm * v_norm)
    e2 = tl.exp(2.0 * cos)
    y = (e2 - 1.0) / (e2 + 1.0)
    b = tl.load(b_ptr)
    tl.store(out_ptr + pid, y + b)


class ModelNew(nn.Module):
    def __init__(self, vector_size, bias_shape):
        super().__init__()
        self.vector = nn.Parameter(torch.randn(vector_size))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, N = x.shape
        out = torch.empty((B,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cosine_tanh_bias_kernel[(B,)](
            x, self.vector, self.bias, out, N, 1e-8, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
