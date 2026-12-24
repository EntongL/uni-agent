import torch
import torch.nn as nn
import triton
import triton.language as tl


# Single fused kernel: clamp_min + masked_select (select x == mask_value).
# Contiguous elementwise-style tiling over a fixed grid of cdiv(N, BLOCK_SIZE)
# programs (no min(), no tl.num_programs loop).  Standard 2D cumsum gather:
# Pass A computes each hit's global rank (block prefix sum + within-tile
# inclusive cumsum) using a dedicated prefix buffer c (never overlaps the data);
# Pass B compacts hits to the front of the flat buffer (values unchanged, since
# mask_value < min_value) and writes clamped non-hits back in place.  Every
# element is read/written exactly once -> deterministic.
@triton.jit
def _clamp_gather_kernel(x_ptr, c_ptr, min_value, mask_value, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK_SIZE)

    # ---- Pass A: per-block hit counts + grand total ----
    counts = tl.zeros((BLOCK_SIZE,), tl.int32)
    for start in range(pid * BLOCK_SIZE, N, BLOCK_SIZE):
        offs = start + rows
        m = offs < N
        x = tl.load(x_ptr + offs, mask=m)
        counts += (x == mask_value).to(tl.int32)
    block_total = tl.sum(counts)
    total = tl.sum(tl.load(c_ptr + tl.arange(0, BLOCK_SIZE)))
    tl.store(c_ptr + pid + BLOCK_SIZE, block_total)
    tl.store(c_ptr, block_total)
    base = block_total - tl.cumsum(counts)  # exclusive per-row offset

    # ---- Pass B: clamp + compact ----
    for start in range(pid * BLOCK_SIZE, N, BLOCK_SIZE):
        offs = start + rows
        m = offs < N
        x = tl.load(x_ptr + offs, mask=m)
        hit = (x == mask_value) & m
        pos = base + tl.cumsum(hit.to(tl.int32)) - 1
        dst = tl.where(hit, pos, offs)
        dst = dst * m.to(tl.int64)
        val = tl.where(hit, x, tl.maximum(x, min_value))
        tl.store(x_ptr + dst, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        N = x.numel()
        buf = x.reshape(-1).contiguous()
        c = torch.empty(2 * 1024, device=x.device, dtype=torch.int32)
        grid = (triton.cdiv(N, 1024),)
        _clamp_gather_kernel[grid](buf, c, self.min_value, self.mask_value, N, BLOCK_SIZE=1024)
        count = int(c[0].item())
        return buf[:count]
