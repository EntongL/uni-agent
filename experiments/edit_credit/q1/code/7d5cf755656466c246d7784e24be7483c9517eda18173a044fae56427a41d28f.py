import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # tanh(x) = 2 / (1 + exp(-2x)) - 1
    t = 2.0 / (1.0 + tl.exp(-2.0 * x)) - 1.0
    # softmax along dim 1
    t_max = tl.max(t, axis=0)
    exp_t = tl.exp(t - t_max)
    # zero out masked lanes from the sum
    exp_t = tl.where(mask, exp_t, 0.0)
    result = exp_t / tl.sum(exp_t, axis=0)
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        _tanh_softmax_kernel[(rows,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
