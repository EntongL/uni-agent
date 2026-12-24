import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel(X, Out, n_rows, T, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < T
    base = X + row * T
    x = tl.load(base + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    x_shift = x - x_max
    exp = tl.exp(x_shift)
    log_sum = tl.log(tl.sum(exp, axis=0))
    log_softmax = x_shift - log_sum
    out = tl.math.tanh(log_softmax)
    tl.store(Out + row * T + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        out = torch.empty_like(x, device=x.device, dtype=x.dtype)
        T = x.shape[-1]
        n_rows = x.numel() // T
        BLOCK = triton.next_power_of_2(T)
        _logsoftmax_tanh_kernel[(n_rows,)](
            x, out, n_rows, T, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
