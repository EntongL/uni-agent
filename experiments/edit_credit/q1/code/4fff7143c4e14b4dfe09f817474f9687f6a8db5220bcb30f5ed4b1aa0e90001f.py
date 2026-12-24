import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_addcmul_kernel(
    x_ptr,          # input, shape (M, N)
    w_ptr,          # weight, shape (M, N)
    b_ptr,          # bias, shape (M, N)
    out_ptr,        # output, shape (M, N)
    M, N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x_row = x_ptr + row * N + cols
    x = tl.load(x_row, mask=mask, other=float('-inf'))

    # softmax along dim=1 (the N axis)
    x_max = tl.max(x, 0)
    # avoid inf - inf
    x_shifted = tl.where(mask, x - x_max, float('-inf'))
    exp = tl.exp(x_shifted)
    denom = tl.sum(exp, 0)
    sm = exp / denom

    w = tl.load(w_ptr + row * N + cols, mask=mask, other=0.0)
    b = tl.load(b_ptr + row * N + cols, mask=mask, other=0.0)

    res = sm + w * b
    tl.store(out_ptr + row * N + cols, res, mask=mask)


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
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_addcmul_kernel[(M,)](
            x, self.weight, self.bias, out,
            M, N,
            BLOCK_N=BLOCK_N,
        )
        return out
