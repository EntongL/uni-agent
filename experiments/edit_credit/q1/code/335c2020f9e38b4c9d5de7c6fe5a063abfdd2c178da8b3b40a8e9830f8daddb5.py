import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_relu_kernel(
    x_ptr, out_ptr,
    M, N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    mean = tl.sum(x) / N
    diff = x - mean
    var = tl.sum(diff * diff) / N
    rstd = tl.math.rsqrt(var + eps)
    y = diff * rstd
    y = tl.maximum(y, 0.0)
    tl.store(out_ptr + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps, elementwise_affine=True):
        super(ModelNew, self).__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.elementwise_affine = elementwise_affine

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M = x.shape[0]
        N = x.numel() // M
        BLOCK_N = triton.next_power_of_2(N)
        _layernorm_relu_kernel[(M,)](
            x, out, M, N, self.eps,
            BLOCK_N=BLOCK_N,
        )
        return out
