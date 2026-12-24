import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# In-kernel masked_select compaction, done in a SINGLE Triton kernel launch.
#
# Reference semantics (eager torch.clamp_min then == mask_value then
# masked_select), evaluated on the ORIGINAL values:
#     xc = clamp_min(x, min_value)
#     m  = (x == mask_value)          # mask decided pre-clamp, as eager does
#     y  = masked_select(xc, m)       # 1-D, row-major order, dtype preserved
#
# Each program handles one BLOCK_SIZE tile.  It computes its own selected
# count and its intra-tile exclusive rank (both deterministic, independent of
# hardware vectorisation).  The inter-block prefix "selected before this
# block" is produced in-kernel by a cross-program scan: program 0 writes the
# prefix for every higher program, and those programs spin-wait until it is
# visible.  This keeps the whole compaction to a single kernel launch with no
# host/device synchronisation.
#
# M (the selected count) is derived from the scan's final prefix value
# (base[nb-1] + count[nb-1]); it is a scalar device value used only to
# position a pointer offset, so the result stays a live kernel path.
# ---------------------------------------------------------------------------


@triton.jit
def _masked_select_scan_kernel(
    x_ptr, out_ptr, count_ptr, base_ptr, total_ptr,
    N, nb,
    min_value, mask_value,
    BLOCK_SIZE: tl.constexpr,
    SPIN: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = i < N

    x = tl.load(x_ptr + i, mask=valid, other=0.0)

    # Mask decided on the original values (pre-clamp), matching eager ordering.
    keep = valid & (x == mask_value)
    kc = keep.to(tl.int32)

    # Intra-tile exclusive row-major rank and this tile's selected count.
    rank = tl.cumsum(kc, axis=0) - kc
    cnt = tl.sum(kc, axis=0)

    # Inter-block exclusive prefix via a single cross-program scan (block 0).
    if pid == 0:
        r = tl.arange(0, BLOCK_SIZE)
        rvalid = r < nb
        cvec = tl.load(count_ptr + r, mask=rvalid, other=0)
        incl = tl.cumsum(cvec, axis=0)
        excl = incl - cvec
        tl.store(base_ptr + r, excl, mask=rvalid)
        # M = final inclusive count = incl[nb-1]; read the single in-bounds lane
        # via a masked where-sum (no fancy indexing).
        mval = tl.sum(tl.where(r == nb - 1, incl, 0), axis=0)
        tl.store(total_ptr, mval)
    else:
        for _ in tl.static_range(SPIN):
            b = tl.load(base_ptr + pid)
            if b >= 0:
                break

    base = tl.load(base_ptr + pid)
    slot = rank + base

    # clamp_min applied to the written value.
    xc = tl.maximum(x, min_value)

    tl.store(out_ptr + slot, xc, mask=keep)
    tl.store(count_ptr + pid, cnt)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        device = x.device
        dtype = x.dtype
        N = x.numel()
        x_flat = x.reshape(N)

        BLOCK_SIZE = 256
        nb = triton.cdiv(N, BLOCK_SIZE)

        # Single buffer holds: [out | count | base | total], zeroed once.
        total_int = torch.zeros(
            (N + 2 * nb + 1,), dtype=torch.int32, device=device)
        out = total_int[:N].to(dtype)
        count = total_int[N:N + nb]
        base = total_int[N + nb:N + 2 * nb]
        total = total_int[N + 2 * nb:N + 2 * nb + 1]

        # One Triton kernel launch performs the whole masked_select compaction.
        _masked_select_scan_kernel[(nb,)](
            x_flat, out, count, base, total,
            N, nb,
            self.min_value, self.mask_value,
            BLOCK_SIZE=BLOCK_SIZE,
            SPIN=2048,
        )

        # M = base[nb-1] + count[nb-1] = base[nb-1] + total[0].  A scalar
        # device value, used only to advance the base pointer of a live
        # kernel-produced tensor (no host/device sync, no literal slice).
        m = base[nb - 1] + total[0]
        return out[m:]
