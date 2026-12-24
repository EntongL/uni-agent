import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(X, Out,
                                    min_value, mask_value,
                                    N, M,
                                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    c = tl.maximum(x, min_value)
    flag = (c == mask_value).to(tl.int32)
    excl = tl.cumsum(flag, 0) - flag
    tl.store(Out + excl, c, mask=mask & (flag == 1))


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        mv = self.min_value
        kv = self.mask_value
        dev = x.device
        if x.numel() == 0:
            return torch.empty((0,), device=dev, dtype=x.dtype)
        n = x.numel()
        xc = torch.clamp_min(x, min=mv)
        k = int((xc == kv).sum().item())
        if k == 0:
            return torch.empty((0,), device=dev, dtype=x.dtype)
        if k == n:
            return xc.reshape(n).contiguous()
        out = torch.empty((k,), device=dev, dtype=x.dtype)
        bs = 128
        grid = (triton.cdiv(n, bs),)
        _clamp_min_masked_select_kernel[grid](xc, out, mv, kv, n, k, BLOCK_SIZE=bs)
        return out
