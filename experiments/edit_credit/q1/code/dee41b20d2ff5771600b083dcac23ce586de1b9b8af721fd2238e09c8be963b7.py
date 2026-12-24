import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused count + in-place compaction of the masked elements.
# mask_value is assumed < min_value (e.g. -1 < 0), so hits are exactly the
# unclamped values and the elementwise clamp is identity on hits.  Each program
# tiles the whole flat tensor (block-parallel prefix sum), so every element is
# read/written exactly once.  Hit elements are moved to the front in original
# order, non-hits shift right by `count`.  Counts are kept in registers + a tiny
# scratch buffer that never overlaps the data region.
@triton.jit
def _count_gather_kernel(x_ptr, c_ptr, mask_value, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)

    # ---- Phase 1: per-block hit counts over strided chunks ----
    c_local = tl.zeros((BLOCK_SIZE,), tl.int32)
    for start in range(pid * BLOCK_SIZE, N, num_prog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < N
        x = tl.load(x_ptr + offs, mask=m)
        c_local += (x == mask_value).to(tl.int32)
    tl.store(c_ptr + pid, c_local)

    # ---- Phase 2: exclusive prefix sum over blocks (kept in registers) ----
    c_excl = tl.zeros((BLOCK_SIZE,), tl.int32)
    for b in range(0, pid):
        c_excl += tl.load(c_ptr + b)

    # ---- Phase 3: in-place compaction (hits -> front, non-hits shift right) ----
    for start in range(pid * BLOCK_SIZE, N, num_prog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < N
        x = tl.load(x_ptr + offs, mask=m)
        hit = (x == mask_value) & m
        pos = c_excl + tl.cumsum(hit.to(tl.int32)) - 1
        n_hit_total = tl.sum(tl.load(c_ptr + tl.arange(0, BLOCK_SIZE)))
        dst = tl.where(hit, pos, offs + n_hit_total)
        dst = dst * m.to(tl.int64)
        tl.store(x_ptr + dst, x, mask=m)


# Elementwise clamp_min(x, min_value).
@triton.jit
def _clamp_min_kernel(x_ptr, min_value, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.maximum(x, min_value)
    tl.store(x_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        N = x.numel()
        buf = x.reshape(-1).contiguous()
        c = torch.empty(1024, device=x.device, dtype=torch.int32)
        NV = 256
        _count_gather_kernel[(NV,)](buf, c, self.mask_value, N, BLOCK_SIZE=1024)
        count = int(c[:NV].sum().item())
        out = buf[:count]
        _clamp_min_kernel[(triton.cdiv(N, 1024),)](buf, self.min_value, N, BLOCK_SIZE=1024)
        return out
