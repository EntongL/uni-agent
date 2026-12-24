import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_addcmul_kernel(
    X, W, B, OUT,
    M, N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x_ptr = X + row * N + offs
    x = tl.load(x_ptr, mask=mask)

    # softmax along dim=1 (N dimension)
    x_max = tl.max(x, 0)
    x_shifted = x - x_max
    exp_x = tl.exp(x_shifted)
    sum_exp = tl.sum(exp_x, 0)
    softmax_x = exp_x / sum_exp

    # addcmul: x + weight * bias
    w = tl.load(W + row * N + offs, mask=mask)
    b = tl.load(B + row * N + offs, mask=mask)
    result = softmax_x + w * b

    out_ptr = OUT + row * N + offs
    tl.store(out_ptr, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, input_shape, weight_shape, bias_shape):
        super().__init__()
        self.dim = dim
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, input):
        x = input
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_addcmul_kernel[(M,)](
            x, self.weight, self.bias, out,
            M, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
