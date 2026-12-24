import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel(X, Out, R, L, BLOCK_L: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_L)
    mask = cols < L
    base = row * L
    x = tl.load(X + base + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    x_shift = x - x_max
    exp = tl.exp(x_shift)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = x_shift - tl.log(sum_exp)
    # Stable tanh: for y>=0, tanh(y)=(1-e^{-2y})/(1+e^{-2y}); for y<0 use -tanh(-y).
    # Equivalent: tanh(y) = 1 - 2/(exp(2y)+1) for y>=0; tanh(y) = -1 + 2/(exp(-2y)+1) for y<0.
    # Use a single stable form based on sign.
    pos = tl.where(log_softmax >= 0.0, 1.0, 0.0)
    # For positive: 1 - 2/(exp(2y)+1)
    e_pos = tl.exp(2.0 * log_softmax)
    tanh_pos = 1.0 - 2.0 / (e_pos + 1.0)
    # For negative: -1 + 2/(exp(-2y)+1)
    e_neg = tl.exp(-2.0 * log_softmax)
    tanh_neg = -1.0 + 2.0 / (e_neg + 1.0)
    out = pos * tanh_pos + (1.0 - pos) * tanh_neg
    tl.store(Out + base + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        out = torch.empty_like(x)
        L = x.shape[1]
        R = x.numel() // L
        BLOCK_L = triton.next_power_of_2(L)
        _logsoftmax_tanh_kernel[(R,)](
            x, out, R, L, BLOCK_L=BLOCK_L, num_warps=4
        )
        return out
