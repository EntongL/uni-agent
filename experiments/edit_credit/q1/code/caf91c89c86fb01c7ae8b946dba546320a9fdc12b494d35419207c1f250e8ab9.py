import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel(X, Out, S, L, BLOCK_S: tl.constexpr):
    # Reduce along dim=1 (the S axis). Each program handles one (b, l) column.
    col = tl.program_id(0)  # over S*L columns: b*L + l
    b = col // L
    l = col % L
    offs = tl.arange(0, BLOCK_S)
    mask = offs < S
    # x[b, s, l] lives at (b * S + s) * L + l
    base = (b * S) * L + l
    x = tl.load(X + base + offs * L, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    x_shift = x - x_max
    exp = tl.exp(x_shift)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = x_shift - tl.log(sum_exp)
    # Stable tanh.
    pos = tl.where(log_softmax >= 0.0, 1.0, 0.0)
    e_pos = tl.exp(2.0 * log_softmax)
    tanh_pos = 1.0 - 2.0 / (e_pos + 1.0)
    e_neg = tl.exp(-2.0 * log_softmax)
    tanh_neg = -1.0 + 2.0 / (e_neg + 1.0)
    out = pos * tanh_pos + (1.0 - pos) * tanh_neg
    tl.store(Out + base + offs * L, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        out = torch.empty_like(x)
        B, S, L = x.shape
        BLOCK_S = triton.next_power_of_2(S)
        _logsoftmax_tanh_kernel[(B * L,)](
            x, out, S, L, BLOCK_S=BLOCK_S, num_warps=4
        )
        return out
