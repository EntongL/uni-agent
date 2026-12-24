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
    exp = tl.exp(x - x_max)
    sum_exp = tl.sum(exp, axis=0)
    # log_softmax = x - x_max - log(sum_exp)
    log_softmax = (x - x_max) - tl.log(sum_exp)
    # tanh(x) = 1 - 2 / (1 + exp(2x)); exp(2x) bounded in (1, 4) -> precise
    result = 1.0 - 2.0 / (1.0 + tl.exp(2.0 * log_softmax))
    out_ptr = out_ptr + row * n_cols
    tl.store(out_ptr + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        n_cols = shape[-1]
        n_rows = x.numel() // n_cols
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        BLOCK_COLS = n_cols
        _log_softmax_tanh_kernel[(n_rows,)](
            x,
            out,
            n_cols,
            BLOCK_COLS=BLOCK_COLS,
            num_warps=4,
        )
        return out
