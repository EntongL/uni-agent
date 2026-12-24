import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_triu_kernel(x_ptr, out_ptr, rows, cols, total,
                      BLOCK: tl.constexpr):
    # fixed grid of 256 programs; each loops tiles via num_programs
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    acc = tl.zeros((), dtype=tl.float32)
    for off in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        row = idx // cols
        col = idx % cols
        target = tl.where(col > row, x, 0.0)
        loss = tl.maximum(x, 0.0) - x * target + tl.log(1.0 + tl.exp(-tl.abs(x)))
        acc += tl.sum(tl.where(mask, loss, 0.0))
    tl.atomic_add(out_ptr, acc)


@triton.jit
def _finalize_kernel(partial_ptr, bias_ptr, out_ptr, total):
    s = tl.load(partial_ptr)
    bias = tl.load(bias_ptr)
    tl.store(out_ptr, s / total + bias)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        rows, cols = x.shape
        total = rows * cols
        partial = torch.zeros((), device=x.device, dtype=x.dtype)
        _bce_triu_kernel[(256,)](x, partial, rows, cols, total, BLOCK=1024)
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _finalize_kernel[(1,)](partial, self.bias, out, total)
        return out
