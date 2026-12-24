import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel(x, out,
                            N, C, H, W,
                            BLOCK_C: tl.constexpr):
    # each program handles one (n, h, w) location, reducing over C
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_n = tl.program_id(2)

    # location index for this (n, h, w)
    base = (pid_n * H + pid_h) * W + pid_w  # we'll offset by c * H * W
    HW = H * W
    c_offsets = tl.arange(0, BLOCK_C)
    mask_c = c_offsets < C

    # load x[n, c, h, w] for all c
    ptrs = x + (pid_n * C + c_offsets) * HW + pid_h * W + pid_w
    mask = mask_c
    x_val = tl.load(ptrs, mask=mask, other=float('-inf'))

    # log softmax over c
    x_max = tl.max(x_val, 0)
    exp_x = tl.exp(x_val - x_max)
    sum_exp = tl.sum(exp_x, 0)
    log_sum = tl.log(sum_exp)
    log_softmax = x_val - x_max - log_sum

    tanh_val = tl.math.tanh(log_softmax)
    tl.store(out + (pid_n * C + c_offsets) * HW + pid_h * W + pid_w, tanh_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_C = triton.next_power_of_2(C)
        grid = (H, W, N)
        _logsoftmax_tanh_kernel[grid](x, out, N, C, H, W, BLOCK_C=BLOCK_C)
        return out
