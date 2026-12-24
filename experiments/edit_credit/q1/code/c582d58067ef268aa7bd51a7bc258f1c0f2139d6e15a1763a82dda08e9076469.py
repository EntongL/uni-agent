import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _log2_log_softmax_kernel(X, Y,
                             M, N,
                             BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    x_ptrs = X + pid_m * N + offs_n
    mask_n = offs_n < N
    x = tl.load(x_ptrs, mask=mask_n, other=0.0)
    x = tl.math.log2(x)
    x = tl.where(mask_n, x, float('-inf'))
    xmax = tl.max(x, 0)
    xshifted = x - xmax
    ex = tl.exp(xshifted)
    exsum = tl.sum(ex, 0)
    logsum = tl.math.log(exsum) + xmax
    res = x - logsum
    res = tl.where(mask_n, res, 0.0)
    y_ptrs = Y + pid_m * N + offs_n
    tl.store(y_ptrs, res, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, num_features, dim):
        super().__init__()
        self.num_features = num_features
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        y = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _log2_log_softmax_kernel[(grid,)](x, y, M, N,
                                          BLOCK_N=BLOCK_N)
        return y


def get_inputs():
    batch_size = 128
    num_features = 32
    return [torch.rand(batch_size, num_features) + 1e-6]


def get_init_inputs():
    return [32, 1]
