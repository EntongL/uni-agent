import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(X, Out, FillValue, N,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    ptr = X + off
    v = tl.load(ptr, mask=mask, other=0.0)
    v = tl.where(v == 0, tl.full([BLOCK], FillValue, dtype=v.dtype), v)
    tl.store(Out + off, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256, 1)
        _masked_fill_kernel[grid](
            x, out, self.fill_value, n, BLOCK=1024,
            num_warps=4,
        )
        return out
