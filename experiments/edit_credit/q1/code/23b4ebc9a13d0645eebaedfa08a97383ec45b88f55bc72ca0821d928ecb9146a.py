import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_triu_kernel(x_ptr, bias_ptr, out_ptr, rows, cols, total,
                      NUM_PROGS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros((), dtype=tl.float32)
    for off in range(pid * BLOCK, total, NUM_PROGS * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        row = idx // cols
        col = idx % cols
        target = tl.where(col > row, x, 0.0)
        loss = tl.maximum(x, 0.0) - x * target + tl.log(1.0 + tl.exp(-tl.abs(x)))
        acc += tl.sum(tl.where(mask, loss, 0.0))
    bias = tl.load(bias_ptr)
    # scale partial to its share of the mean, and split bias across programs
    contrib = acc / total + bias / NUM_PROGS
    tl.atomic_add(out_ptr, contrib)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        rows, cols = x.shape
        total = rows * cols
        out = torch.zeros((), device=x.device, dtype=x.dtype)
        _bce_triu_kernel[(256,)](x, self.bias, out, rows, cols, total,
                                 NUM_PROGS=256, BLOCK=1024)
        return out
