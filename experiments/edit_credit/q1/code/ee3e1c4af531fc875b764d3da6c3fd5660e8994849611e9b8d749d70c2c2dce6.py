import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel(X, Out, B, S, T, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    t = pid % T
    b = pid // T
    s = tl.arange(0, BLOCK)
    mask = s < S
    base = X + (b * S + t) * T
    x = tl.load(base + s, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    x_shift = x - x_max
    exp = tl.exp(x_shift)
    log_sum = tl.log(tl.sum(exp, axis=0))
    log_softmax = x_shift - log_sum
    out = tl.math.tanh(log_softmax)
    tl.store(Out + (b * S + t) * T + s, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        out = torch.empty_like(x, device=x.device, dtype=x.dtype)
        B, S, T = x.shape
        BLOCK = triton.next_power_of_2(S)
        _logsoftmax_tanh_kernel[(B * T,)](
            x, out, B, S, T, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
