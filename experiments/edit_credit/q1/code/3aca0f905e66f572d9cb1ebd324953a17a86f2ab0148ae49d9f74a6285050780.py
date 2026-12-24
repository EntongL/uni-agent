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
    BLOCK_N: tl.constexpr,
):
    # Each program handles one (batch, seq) row of length input_size.
    row = tl.program_id(0)
    base = x_ptr + row * input_size
    cols = tl.arange(0, BLOCK_N)
    mask = cols < input_size
    x = tl.load(base + cols, mask=mask, other=float("-inf"))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = tl.log(exp) - tl.log(sum_exp)
    # tanh(z) = (e^z - e^-z) / (e^z + e^-z)
    ez = tl.exp(log_softmax)
    tanh_val = (ez - 1.0 / ez) / (ez + 1.0 / ez)
    tl.store(out_ptr + row * input_size + cols, tanh_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size, seq_length, input_size = x.shape
        grid = (batch_size * seq_length,)
        _log_softmax_tanh_kernel[grid](
            x,
            out,
            seq_length,
            input_size,
            BLOCK_N=triton.next_power_of_2(input_size),
            num_warps=4,
        )
        return out
