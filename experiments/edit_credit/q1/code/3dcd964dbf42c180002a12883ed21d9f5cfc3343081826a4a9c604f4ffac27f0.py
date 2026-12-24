import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_lastdim_kernel(x_ptr, out_ptr, n_rows, last, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * last
    acc = tl.full((BLOCK,), float('-inf'), dtype=tl.float32)
    offs = tl.arange(0, BLOCK)
    mask = offs < last
    vals = tl.load(base + offs, mask=mask, other=float('-inf'))
    acc = tl.maximum(acc, tl.log2(vals.to(tl.float32)))
    tl.store(out_ptr + row, tl.max(acc, axis=0))


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        last = x.shape[-1]
        n_rows = x.numel() // last
        out = torch.empty(x.shape[:-1], device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(last)
        _log2_max_lastdim_kernel[(n_rows,)](x, out, n_rows, last, BLOCK=BLOCK)
        return out
