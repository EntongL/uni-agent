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
    cols = tl.arange(0, BLOCK_COLS)
    x = tl.load(x_ptr + row * n_cols + cols)
    x_max = tl.max(x, axis=0)
    # fused: out = tanh(x - x_max - log(sum(exp(x - x_max))))
    s = tl.log(tl.sum(tl.exp(x - x_max), axis=0))
    z = x - x_max - s
    # tanh via 1 - 2/(1+exp(2z)); exp(2z) in (1,4)
    out = 1.0 - 2.0 / (1.0 + tl.exp(2.0 * z))
    tl.store(out_ptr + row * n_cols + cols, out)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        x = x.contiguous()
        n_cols = x.shape[-1]
        n_rows = x.numel() // n_cols
        out = torch.empty_like(x)
        _log_softmax_tanh_kernel[(n_rows,)](
            x,
            out,
            n_cols,
            BLOCK_COLS=n_cols,
            num_warps=1,
        )
        return out
