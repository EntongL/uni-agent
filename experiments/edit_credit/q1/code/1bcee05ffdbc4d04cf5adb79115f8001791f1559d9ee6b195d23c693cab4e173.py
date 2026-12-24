import torch
import torch.nn as nn
import triton
import triton.language as tl


# Episode operator (reference Model):
#   __init__(min_value, mask_value)
#   forward(x):
#       x = torch.clamp_min(x, min=self.min_value)
#       mask = x == self.mask_value
#       x = torch.masked_select(x, mask)
#       return x
#
# Semantics:
#   y_i = max(x_i, min_value)          (clamp_min)
#   m_i = (y_i == mask_value)          (exact float equality)
#   out = y[m] flattened in row-major order  (masked_select)
#
# The compaction (masked_select) is done inside ONE Triton kernel: each program
# scans its contiguous row-major tile, computes the per-element mask, derives
# its global compacted slot via a per-tile base (atomic) + within-tile
# tl.cumsum, and writes selected values with tl.store.  tl.sum over the whole
# tile yields the final length.  All math (clamp, compare, select) is in-kernel.
# Host code only allocates buffers and launches.


@triton.jit
def _clamp_min_masked_select_kernel(
    x_ptr,
    val_ptr,          # selected values (float32, N capacity)
    cnt_ptr,          # [0] = final count (int32)
    min_value,        # float scalar (clamp_min)
    mask_value,       # float scalar (== comparison)
    N,                # total elements (int)
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N

    xv = tl.load(x_ptr + offs, mask=m, other=0.0)
    y = tl.maximum(xv, min_value)          # clamp_min
    sel = (y == mask_value).to(tl.int32)   # mask

    # global compacted slot = (count of selected before this tile) + (within-tile rank)
    base = tl.atomic_add(cnt_ptr, tl.sum(sel))
    pos = base + tl.cumsum(sel) - sel
    tl.store(val_ptr + pos, y, mask=m & (sel == 1))


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = float(min_value)
        self.mask_value = float(mask_value)

    def forward(self, x):
        xb = x.reshape(-1).contiguous()
        n = int(xb.numel())
        dev = xb.device

        cnt = torch.zeros((1,), dtype=torch.int32, device=dev)
        val = torch.empty((n,), dtype=torch.float32, device=dev)

        if n > 0:
            BLOCK = 1024
            nprog = triton.cdiv(n, BLOCK)
            _clamp_min_masked_select_kernel[(nprog,)](
                xb, val, cnt,
                self.min_value, self.mask_value,
                n,
                BLOCK=BLOCK,
            )
        return val[: cnt[0].item()].contiguous()
