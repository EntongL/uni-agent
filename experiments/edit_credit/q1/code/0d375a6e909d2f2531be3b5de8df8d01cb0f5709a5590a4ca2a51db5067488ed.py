import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(x_ptr, out_ptr, rows, cols, clamp_val, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row >= rows:
        return
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    x = tl.load(x_ptr + row * cols + offs, mask=mask, other=float('-inf'))
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    out = e / tl.sum(e, axis=0)
    tl.store(out_ptr + row * cols + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(cols)
        _clamp_softmax_kernel[(rows,)](
            x, out, rows, cols, self.clamp_val, BLOCK=BLOCK
        )
        return out
