import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(x_ptr, out_ptr, n_rows, n_cols, clamp_val, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * n_cols + offs, mask=mask, other=float("-inf"))
    x = tl.clamp(x, -clamp_val, clamp_val)
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e_sum = tl.sum(e, axis=0)
    out = e / e_sum
    tl.store(out_ptr + row * n_cols + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        if x.dim() != 2 or self.softmax_dim != 1:
            x = torch.clamp(x, min=-self.clamp_val, max=self.clamp_val)
            x = torch.softmax(x, dim=self.softmax_dim)
            return x

        n_rows, n_cols = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _clamp_softmax_kernel[(n_rows,)](
            x, out, n_rows, n_cols, self.clamp_val, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
