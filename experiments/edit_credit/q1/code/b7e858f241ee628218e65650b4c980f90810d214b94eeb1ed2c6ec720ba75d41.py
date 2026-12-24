import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(X, Out, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + pid * total + offs, mask=mask, other=0.0)
    # silu: x * sigmoid(x)
    silu_x = x * tl.sigmoid(x)
    # set masked to -inf so they don't win argmax
    silu_x = tl.where(mask, silu_x, float('-inf'))
    max_val = tl.max(silu_x, axis=0)
    # argmax: index of first occurrence of max
    is_max = (silu_x == max_val) & mask
    idx = tl.where(is_max, offs, BLOCK)
    result = tl.min(idx, axis=0)
    tl.store(Out + pid, result)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        total = x.shape[1] * x.shape[2] * x.shape[3]
        out = torch.empty(batch_size, device=x.device, dtype=torch.int64)
        _silu_argmax_kernel[(batch_size,)](x, out, total, BLOCK=4096)
        return out
