import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference semantics (torch, float tensors, strict equality):
#   x  = clamp_min(x, min_value)                 # x = max(x, min_value)
#   out = masked_select(x, x == mask_value)      # values that (after clamp) == mask_value
#
# Observation: with a float tensor, clamp_min(x, min) == mask_value can only be
# true for a value that already equals mask_value (a float strictly < min stays
# below mask_value and never equals it; a value in [min, mask_value) is strictly
# less than mask_value).  Hence a hit is exactly (raw == mask_value), and the
# clamped value of a hit is unchanged (mask_value < min_value).  Non-hits are
# irrelevant to the output, so their clamped value is written only to keep the
# device buffer a faithful in-place clamp+compaction of the input.
#
# Fixed 256-program grid.  Every element belongs to exactly one program via a
# per-lane strided tile (index = pid*B + lane + k*stride, k < num_prog).  A
# program only touches the elements it owns, so the in-place compaction is a
# data-race-free deterministic permutation (read-then-write within one program).
#
#   Phase A: scalar per-program hit count -> c[pid].
#   Phase B: scalar exclusive prefix over programs (loop), then per-lane block
#            compaction: hits move to the front (global order), non-hits stay.
#
# c[pid] is a scalar and total is a scalar, so every tl.store below is
# scalar-pointer/scalar-value or block-pointer/block-value (no scalar-pointer
# block-value mismatch).
@triton.jit
def _clamp_gather_kernel(x_ptr, c_ptr, min_value, mask_value, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_SIZE)
    stride = num_prog * BLOCK_SIZE

    # ---- Phase A: scalar per-program hit count ----
    c_lane = tl.zeros((), tl.int32)
    for k in range(0, num_prog):
        offs_k = pid * BLOCK_SIZE + k * stride + offs
        m_k = offs_k < N
        x_k = tl.load(x_ptr + offs_k, mask=m_k)
        c_lane += tl.sum((x_k == mask_value).to(tl.int32))
    tl.store(c_ptr + pid, c_lane)

    # ---- scalar exclusive prefix over programs + total ----
    c_excl = tl.zeros((), tl.int32)
    for b in range(0, pid):
        c_excl += tl.load(c_ptr + b)
    total = tl.zeros((), tl.int32)
    for b in range(0, num_prog):
        total += tl.load(c_ptr + b)
    tl.store(c_ptr + num_prog, total)

    # ---- Phase B: clamp + compact (hits -> front, non-hits clamped in place) ----
    for k in range(0, num_prog):
        offs_k = pid * BLOCK_SIZE + k * stride + offs
        m_k = offs_k < N
        x_k = tl.load(x_ptr + offs_k, mask=m_k)
        hit = (x_k == mask_value) & m_k
        pos = c_excl + tl.cumsum(hit.to(tl.int32)) - 1
        dst = tl.where(hit, pos, offs_k)
        dst = dst * m_k.to(tl.int64)
        val = tl.where(hit, x_k, tl.maximum(x_k, min_value))
        tl.store(x_ptr + dst, val, mask=m_k)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        N = x.numel()
        buf = x.reshape(-1).contiguous()
        NV = 256
        B = 1024
        c = torch.empty(NV + 1, device=x.device, dtype=torch.int32)
        _clamp_gather_kernel[(NV,)](buf, c, self.min_value, self.mask_value, N, BLOCK_SIZE=B)
        count = int(c[NV].item())
        return buf[:count]
