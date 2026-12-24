import torch
import torch.nn as nn
import triton
import triton.language as tl


# K1: per-block hit counts (one contiguous tile per program) + grand total.
@triton.jit
def _count_kernel(x_ptr, c_ptr, mask_value, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(x_ptr + offs, mask=m)
    cnt = tl.sum((x == mask_value).to(tl.int32))
    tl.store(c_ptr + pid, cnt)
    tl.store(c_ptr, cnt)  # cross-block sum; only read after all writes -> safe


# K2: clamp + scatter hits to the front of a fresh output buffer (exclusive
# per-block offset + within-block inclusive cumsum).  Non-hits are not written
# to the output (masked_select drops them); hits are unchanged (mask_value <
# min_value).  Reads x + c, writes only out -> deterministic, no data overlap.
@triton.jit
def _scatter_kernel(x_ptr, c_ptr, out_ptr, min_value, mask_value, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(x_ptr + offs, mask=m)
    excl = tl.load(c_ptr + BLOCK_SIZE + pid)
    hit = (x == mask_value) & m
    pos = excl + tl.cumsum(hit.to(tl.int32)) - 1
    pos = pos * hit.to(tl.int64)
    val = tl.maximum(x, min_value)
    tl.store(out_ptr + pos, val, mask=hit)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        N = x.numel()
        buf = x.reshape(-1)
        G = triton.cdiv(N, 1024)
        c = torch.empty(2 * 1024, device=x.device, dtype=torch.int32)
        out = torch.empty(N, device=x.device, dtype=x.dtype)
        _count_kernel[(G,)](buf, c, self.mask_value, N, BLOCK_SIZE=1024)
        _scatter_kernel[(G,)](buf, c, out, self.min_value, self.mask_value, N, BLOCK_SIZE=1024)
        count = int(c[0].item())
        return out[:count]
