import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(x_ptr, out_ptr,
                            M, N,
                            BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask)
    x_max = tl.max(x, 0)
    x_shifted = tl.exp(x - x_max)
    sum_exp = tl.sum(x_shifted, 0)
    softmax = x_shifted / sum_exp
    # sigmoid
    sigmoid = tl.sigmoid(softmax)
    tl.store(out_ptr + row * N + offs, sigmoid, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, dim):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        # x is (batch_size, num_features), softmax over dim=1
        M, N = x.shape
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_sigmoid_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
