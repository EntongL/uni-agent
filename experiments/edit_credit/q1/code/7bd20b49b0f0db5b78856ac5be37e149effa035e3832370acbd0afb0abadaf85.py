import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_tanh_kernel(
    x_ptr,
    out_ptr,
    seq_length,
    input_size,
    BLOCK_S: tl.constexpr,
):
    # Softmax is along dim=1 (seq_length). Each program handles one
    # (batch, input) column of length seq_length.
    pid = tl.program_id(0)
    b = pid // input_size
    i = pid % input_size
    base = x_ptr + b * seq_length * input_size + i
    cols = tl.arange(0, BLOCK_S)
    mask = cols < seq_length
    x = tl.load(base + cols * input_size, mask=mask, other=float("-inf"))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = tl.log(exp) - tl.log(sum_exp)
    ez = tl.exp(log_softmax)
    tanh_val = (ez - 1.0 / ez) / (ez + 1.0 / ez)
    tl.store(out_ptr + b * seq_length * input_size + i + cols * input_size,
             tanh_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size, seq_length, input_size = x.shape
        grid = (batch_size * input_size,)
        _log_softmax_tanh_kernel[grid](
            x,
            out,
            seq_length,
            input_size,
            BLOCK_S=triton.next_power_of_2(seq_length),
            num_warps=4,
        )
        return out
