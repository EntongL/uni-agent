import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(X, Out, Count,
                                    min_value, mask_value,
                                    N,
                                    BLOCK_SIZE: tl.constexpr):
    # Single program: loop tiles over the whole tensor, maintain a running
    # global exclusive prefix of the (c == mask_value) flags, scatter the
    # clamped selected values into Out at their global compacted offset, and
    # record the total selected count in Count.
    running = 0
    for start in tl.range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        c = tl.maximum(x, min_value)
        flag = (c == mask_value).to(tl.int32)
        excl = tl.cumsum(flag, 0) - flag
        dest = running + excl
        tl.store(Out + dest, c, mask=mask & (flag == 1))
        running += tl.sum(flag, 0)
    tl.store(Count, running)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        mv = self.min_value
        kv = self.mask_value
        n = x.numel()
        dev = x.device
        out = torch.empty((n,), device=dev, dtype=x.dtype)
        cnt = torch.empty((1,), device=dev, dtype=torch.int32)
        bs = 1024
        _clamp_min_masked_select_kernel[(1,)](x, out, cnt, mv, kv, n, BLOCK_SIZE=bs)
        k = int(cnt.item())
        return out[:k]
