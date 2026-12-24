import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    # sum over full row: only one col block if N <= BLOCK_N
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = (x - x_max) - tl.log(sum_exp)
    # gelu (erf form)
    gelu = 0.5 * log_softmax * (1.0 + tl.math.erf(log_softmax * 0.7071067811865476))
    tl.store(Out + row * N + cols, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK_N = 128
        grid = (rows, tl.cdiv(cols, BLOCK_N))
        _logsoftmax_gelu_kernel[grid](x, out, cols, BLOCK_N=BLOCK_N)
        return out
