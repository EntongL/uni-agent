import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_softmax_kernel(X, W, Out,
                          N,
                          BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    # load row of x: shape (BLOCK_N,)
    x_row = tl.load(X + pid_m * N + offs_n, mask=mask_n, other=float('-inf'))
    # load weight: shape (BLOCK_N,)
    w = tl.load(W + offs_n, mask=mask_n, other=0.0)

    # PReLU: relu(x) + w * min(x, 0)
    x_pos = tl.maximum(x_row, 0.0)
    x_neg = tl.minimum(x_row, 0.0)
    prelu = x_pos + w * x_neg

    # softmax along the row (dim=1)
    m = tl.max(prelu, axis=0)
    exp_prelu = tl.exp(prelu - m)
    sum_exp = tl.sum(exp_prelu, axis=0)
    result = exp_prelu / sum_exp

    # store
    tl.store(Out + pid_m * N + offs_n, result, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features, num_parameters, dim):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=0.25)
        self.softmax = dim
        self.in_features = in_features
        self.num_parameters = num_parameters

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _prelu_softmax_kernel[(M,)](x, self.prelu.weight, out, N,
                                     BLOCK_N=BLOCK_N)
        return out
