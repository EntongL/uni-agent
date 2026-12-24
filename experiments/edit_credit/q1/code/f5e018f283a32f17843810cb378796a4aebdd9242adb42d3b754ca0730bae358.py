import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_tanh_kernel(
    x_ptr,
    out_ptr,
    n_cols,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    cols = tl.arange(0, BLOCK_COLS)
    mask = cols < n_cols
    x = tl.load(base + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    shifted = x - x_max
    exp = tl.exp(shifted)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = shifted - tl.log(sum_exp)
    # tanh = (exp(2z) - 1) / (exp(2z) + 1)
    t = tl.exp(2.0 * log_softmax)
    result = (t - 1.0) / (t + 1.0)
    out_ptr = out_ptr + row * n_cols
    tl.store(out_ptr + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        out = torch.empty_like(x)
        n_cols = x.shape[-1]
        n_rows = x.numel() // n_cols
        BLOCK_COLS = triton.next_power_of_2(n_cols)
        _log_softmax_tanh_kernel[(n_rows,)](
            x,
            out,
            n_cols,
            BLOCK_COLS=BLOCK_COLS,
            num_warps=4,
        )
        return out
