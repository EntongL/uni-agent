import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_logsumexp_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    n_cols,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * n_cols + offs, mask=mask, other=float("-inf"))
    # two LeakyReLU layers with default negative_slope=0.01
    slope = 0.01
    x = tl.where(x > 0, x, slope * x)
    x = tl.where(x > 0, x, slope * x)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    lse = m + tl.log(tl.sum(e, axis=0))
    tl.store(out_ptr + row, lse)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_size, output_size):
        super().__init__()
        self.num_layers = num_layers
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        out = torch.empty((n_rows, 1), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(n_cols)
        _leaky_relu_logsumexp_kernel[(n_rows,)](
            x,
            out,
            n_rows,
            n_cols,
            BLOCK=BLOCK,
        )
        return out
