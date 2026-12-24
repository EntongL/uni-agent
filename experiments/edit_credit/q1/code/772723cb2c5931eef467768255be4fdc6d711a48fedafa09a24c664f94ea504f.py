import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_layernorm_kernel(
    x_ptr,          # [M, N] input (pre-sigmoid)
    weight_ptr,     # [N]
    bias_ptr,       # [N]
    out_ptr,        # [M, N]
    M,              # batch size
    N,              # feature size (normalized dim)
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + row * N + offs)
    s = tl.sigmoid(x)
    mean = tl.sum(s) / N
    diff = s - mean
    var = tl.sum(diff * diff) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + offs)
    b = tl.load(bias_ptr + offs)
    y = diff * rstd * w + b
    tl.store(out_ptr + row * N + offs, y)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(normalized_shape))
        self.bias = nn.Parameter(torch.randn(normalized_shape))
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _sigmoid_layernorm_kernel[(M,)](
            x, self.weight, self.bias, out, M, N, self.eps, BLOCK_N
        )
        return out
