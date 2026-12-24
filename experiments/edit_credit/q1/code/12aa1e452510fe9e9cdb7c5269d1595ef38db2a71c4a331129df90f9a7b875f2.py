import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fixed 256-program block-parallel prefix sum over per-block hit counts.
# Writes the exclusive per-block offset to c_ptr[pid] and the grand total to
# c_ptr[num_prog].  Reads x but never writes it.
@triton.jit
def _prefix_kernel(x_ptr, c_ptr, mask_value, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)

    c_local = tl.zeros((BLOCK_SIZE,), tl.int32)
    for start in range(pid * BLOCK_SIZE, N, num_prog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < N
        x = tl.load(x_ptr + offs, mask=m)
        c_local += (x == mask_value).to(tl.int32)
    tl.store(c_ptr + pid, c_local)

    c_excl = tl.zeros((BLOCK_SIZE,), tl.int32)
    for b in range(0, pid):
        c_excl += tl.load(c_ptr + b)
    total = tl.sum(tl.load(c_ptr + tl.arange(0, BLOCK_SIZE)))
    tl.store(c_ptr + num_prog, total)
    tl.store(c_ptr + pid + num_prog, c_excl)


# Clamp + gather.  Reads the precomputed per-block exclusive offsets and total
# from c_ptr, then performs a single in-place permutation of the flat buffer:
# hit elements go to the front in original order (values unchanged since they are
# < min_value), non-hit elements are clamped and written back to the tail.
# Every element is read and written exactly once (deterministic).
@triton.jit
def _clamp_gather_kernel(x_ptr, c_ptr, min_value, mask_value, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)

    total = tl.load(c_ptr + num_prog)
    c_excl = tl.load(c_ptr + pid + num_prog)

    for start in range(pid * BLOCK_SIZE, N, num_prog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < N
        x = tl.load(x_ptr + offs, mask=m)
        hit = (x == mask_value) & m
        pos = c_excl + tl.cumsum(hit.to(tl.int32)) - 1
        clamped = tl.maximum(x, min_value)
        dst = tl.where(hit, pos, offs + total)
        dst = dst * m.to(tl.int64)
        val = tl.where(hit, x, clamped)
        tl.store(x_ptr + dst, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        N = x.numel()
        buf = x.reshape(-1).contiguous()
        NV = 256
        c = torch.empty(2 * NV, device=x.device, dtype=torch.int32)
        _prefix_kernel[(NV,)](buf, c, self.mask_value, N, BLOCK_SIZE=1024)
        _clamp_gather_kernel[(NV,)](buf, c, self.min_value, self.mask_value, N, BLOCK_SIZE=1024)
        count = int(c[NV].item())
        return buf[:count]
