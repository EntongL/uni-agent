import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    x_max = tl.max(x, axis=0)
    shifted = x - x_max
    exp = tl.exp(shifted)
    log_sum = tl.log(tl.sum(exp, axis=0))
    log_softmax = shifted - log_sum
    # gelu (tanh approximation)
    ls3 = log_softmax * log_softmax * log_softmax
    inner = 0.7978845608028654 * (log_softmax + 0.044715 * ls3)
    tanh_inner = 2 * tl.exp(2 * inner) / (1 + tl.exp(2 * inner)) - 1
    gelu = 0.5 * log_softmax * (1 + tanh_inner)
    tl.store(out_ptr + row * N + cols, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _logsoftmax_gelu_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out
