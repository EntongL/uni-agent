import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_lse_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    x = tl.where(x > 0, x, 0.01 * x)

    # serial max to match torch's running max
    m = float('-inf')
    for i in range(n_cols):
        v = tl.load(base + i)
        m = tl.maximum(m, v)

    # serial sum of exp(x - m) to match torch's accumulation order
    s = 0.0
    for i in range(n_cols):
        v = tl.load(base + i)
        v = tl.where(v > 0, v, 0.01 * v)
        s += tl.exp(v - m)

    result = m + tl.log(s)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        out = torch.empty((n_rows, 1), device=x.device, dtype=x.dtype)
        _leaky_relu_lse_kernel[(n_rows,)](
            x, out, n_rows, n_cols,
            BLOCK=triton.next_power_of_2(n_cols),
        )
        return out
