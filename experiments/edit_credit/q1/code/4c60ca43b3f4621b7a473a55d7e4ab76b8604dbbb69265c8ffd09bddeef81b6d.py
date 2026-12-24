import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    # load full row
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + base + cols, mask=mask, other=float('-inf'))
    # softmax along dim=1
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    softmax = exp_x / tl.sum(exp_x, axis=0)
    # exp of softmax
    result = tl.exp(softmax)
    tl.store(Out + base + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _softmax_exp_kernel[grid](x, out, N, BLOCK_N=BLOCK_N)
        return out
