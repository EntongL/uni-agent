import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(X, Out, C, H, W):
    pid = tl.program_id(0)
    # each program handles one batch element: shape (C, H, W)
    # flatten the C*H*W elements
    total = C * H * W
    # load all elements for this batch, apply silu, find argmax
    # total = 3*32*32 = 3072, use a block
    BLOCK = 4096
    offs = tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + pid * total + offs, mask=mask, other=0.0)
    # silu: x * sigmoid(x)
    silu_x = x * tl.sigmoid(x)
    # set masked to -inf so they don't win argmax
    silu_x = tl.where(mask, silu_x, float('-inf'))
    max_val = tl.max(silu_x, axis=0)
    # argmax: index of first occurrence of max
    # compare equal to max, find min index among those
    is_max = (silu_x == max_val) & mask
    # index of first max: use where to set non-max to large, then min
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
        C = x.shape[1]
        H = x.shape[2]
        W = x.shape[3]
        out = torch.empty(batch_size, device=x.device, dtype=torch.int64)
        _silu_argmax_kernel[(batch_size,)](x, out, C, H, W)
        return out
