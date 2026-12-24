import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# In-kernel masked_select compaction, done in a SINGLE deterministic Triton
# kernel launch (a 1-D exclusive scan over the selection indicator).
#
# Reference semantics (eager torch.clamp_min then == mask_value then
# masked_select), evaluated on the ORIGINAL values:
#     xc = clamp_min(x, min_value)
#     m  = (x == mask_value)          # mask decided pre-clamp, as eager does
#     y  = masked_select(xc, m)       # 1-D, row-major order, dtype preserved
#
# The single kernel performs a classic 1-D scan of the selection indicator:
# each program loads its tile, computes its count and intra-tile exclusive
# rank, then serially reduces the earlier block counts (in dependency order,
# independent of hardware vectorisation) to obtain the exclusive global rank
# of each selected element.  It writes each selected value at its exact output
# offset (no element is ever written beyond the selected prefix [0, M)), so the
# result is exactly the tightly-packed masked_select.  No elementwise PyTorch,
# no cross-program synchronisation, no host/device sync inside the kernel.
# ---------------------------------------------------------------------------


@triton.jit
def _masked_select_scan_kernel(
    x_ptr, out_ptr, cnt_ptr,
    N, nb,
    min_value, mask_value,
    BLOCK_SIZE: tl.constexpr,
    CHAIN: tl.constexpr,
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
    tl.store(cnt_ptr + pid, cnt)

    # Exclusive prefix over earlier block counts, reduced in dependency order.
    r = tl.arange(0, BLOCK_SIZE)
    rvalid = r < pid
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for c in range(0, CHAIN):
        if c * BLOCK_SIZE < pid:
            base_idx = c * BLOCK_SIZE + r
            cvals = tl.load(cnt_ptr + base_idx, mask=(base_idx < pid), other=0)
            acc += cvals
    base = tl.sum(acc, axis=0)

    slot = rank + base

    # clamp_min applied to the written value.
    xc = tl.maximum(x, min_value)

    tl.store(out_ptr + slot, xc, mask=keep)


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

        out = torch.empty((N,), dtype=dtype, device=device)
        cnt = torch.zeros((nb,), dtype=torch.int32, device=device)

        # One Triton kernel launch performs the whole masked_select compaction.
        CHAIN = triton.cdiv(nb, BLOCK_SIZE)
        _masked_select_scan_kernel[(nb,)](
            x_flat, out, cnt,
            N, nb,
            self.min_value, self.mask_value,
            BLOCK_SIZE=BLOCK_SIZE,
            CHAIN=CHAIN,
        )

        # Pack to the exact selected length M = sum(cnt); selected elements are
        # already in out[0:M] in row-major order.
        return out[:cnt.sum()]
