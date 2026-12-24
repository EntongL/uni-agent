import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel(x, out,
                            N, C, HW,
                            BLOCK_C: tl.constexpr):
    row = tl.program_id(0)  # each program handles one (n, hw) position
    n = row // HW
    hw = row % HW

    # load C values along dim=1 for this (n, hw)
    c_offsets = tl.arange(0, BLOCK_C)
    mask = c_offsets < C
    # x layout: (N, C, HW), element (n, c, hw) at n*C*HW + c*HW + hw
    x_ptrs = x + (n * C + c_offsets) * HW + hw
    x_val = tl.load(x_ptrs, mask=mask)

    # logsumexp over channel dim
    x_max = tl.max(x_val, 0)
    shifted = tl.exp(x_val - x_max)
    sum_exp = tl.sum(shifted, 0)
    log_sum_exp = x_max + tl.log(sum_exp)

    log_softmax = x_val - log_sum_exp
    y = tl.math.tanh(log_softmax)
    out_ptrs = out + (n * C + c_offsets) * HW + hw
    tl.store(out_ptrs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK_C = triton.next_power_of_2(C)
        _logsoftmax_tanh_kernel[(N * HW,)](x, out, N, C, HW, BLOCK_C=BLOCK_C)
        return out
