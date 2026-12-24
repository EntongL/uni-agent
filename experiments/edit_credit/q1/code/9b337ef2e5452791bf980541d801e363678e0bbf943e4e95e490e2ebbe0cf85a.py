import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_logsumexp_kernel(x_ptr, out_ptr, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * width
    # first pass: max over the width row
    m = float('-inf')
    for off in range(0, width, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < width
        v = tl.load(base + idx, mask=mask, other=float('-inf'))
        m = tl.maximum(m, tl.max(v))
    # second pass: sum of exp
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, width, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < width
        v = tl.load(base + idx, mask=mask, other=float('-inf'))
        acc += tl.exp(v - m)
    s = tl.sum(acc)
    result = m + tl.log(s)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((batch, height, width), device=x.device, dtype=torch.float32)
        _add_logsumexp_kernel[(batch * height,)](
            x, out, width, BLOCK=128,
        )
        return out
