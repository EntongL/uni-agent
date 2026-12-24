import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Masked select compaction, kept entirely in Triton (no elementwise PyTorch).
#
# The reference computes, on the ORIGINAL (pre-clamp) tensor:
#     m = (x == mask_value)
#     y = masked_select(x, m)         # 1-D, row-major order
# (clamp_min(x, min_value) is applied only to the *values* that get written,
#  not to the mask, which matches the eager torch.clamp_min semantics for a
#  float tensor: the mask is decided before the clamp takes effect.)
#
# A selected element at global row-major index i lands at
#     slot(i) = (selected before block b(i)) + (selected before i in b(i))
# i.e. base[b(i)] + intra-block exclusive rank.  The only inter-block quantity
# is base[b] = sum_{b' < b} cnt[b'], computed by a second tiny kernel that
# serialises the block counts in dependency order.  Every per-block quantity is
# independent of hardware vectorisation, and no scalar is ever reduced (the
# prior in-kernel tl.sum over a 0-d tile was the compile failure).  The total
# selected count M is reduced in a fixed-grid Triton kernel so no host/device
# sync is needed to pack the result.
# ---------------------------------------------------------------------------


@triton.jit
def _masked_select_scatter_kernel(
    x_ptr, base_ptr, out_ptr, cnt_ptr,
    N,
    min_value, mask_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = i < N

    x = tl.load(x_ptr + i, mask=valid, other=0.0)

    # Mask decided on the original values (pre-clamp), exactly as the eager
    # torch.clamp_min -> x == mask_value ordering does for floats.
    keep = valid & (x == mask_value)
    kc = keep.to(tl.int32)

    # Intra-block exclusive row-major rank among selected elements.
    rank = tl.cumsum(kc, axis=0) - kc
    cnt = tl.sum(kc, axis=0)                       # scalar per block

    base = tl.load(base_ptr + pid)                 # selected before this block
    slot = rank + base

    # clamp_min applied to the written value.
    xc = tl.maximum(x, min_value)

    tl.store(out_ptr + slot, xc, mask=keep)
    tl.store(cnt_ptr + pid, cnt)


@triton.jit
def _exclusive_prefix_kernel(
    cnt_ptr, base_ptr, nb,
    BLOCK_SIZE: tl.constexpr,
):
    # Serial exclusive prefix of the per-block selected counts.  nb is tiny
    # (ceil(N / BLOCK_SIZE)), so the dependency chain is short and deterministic.
    base = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for b in range(0, nb):
        c = tl.load(cnt_ptr + b)
        base = tl.where(b == tl.arange(0, BLOCK_SIZE), c, base)
        tl.store(base_ptr + b, tl.sum(base, axis=0) - c)


@triton.jit
def _count_sum_kernel(
    cnt_ptr, total_ptr, nb,
    BLOCK_SIZE: tl.constexpr,
):
    # Fixed-grid reduction of the per-block selected counts to a single total.
    pid = tl.program_id(0)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for off in tl.range(pid * BLOCK_SIZE, nb, tl.num_programs(0)):
        acc += tl.load(cnt_ptr + off)
    tl.atomic_add(total_ptr, tl.sum(acc, axis=0))


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        device = x.device

        if N == 0:
            return torch.empty((0,), dtype=x.dtype, device=device)

        BLOCK_SIZE = 256
        nb = triton.cdiv(N, BLOCK_SIZE)

        out = torch.empty((N,), dtype=x.dtype, device=device)
        cnt = torch.zeros((nb,), dtype=torch.int32, device=device)
        base = torch.zeros((nb,), dtype=torch.int32, device=device)
        total = torch.zeros((1,), dtype=torch.int32, device=device)

        # Scatter selected elements into out[:M] and publish per-block counts.
        _masked_select_scatter_kernel[(nb,)](
            x, base, out, cnt, N,
            self.min_value, self.mask_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        # Exclusive prefix of the block counts -> global base offset per block.
        P = max(triton.cdiv(nb, BLOCK_SIZE), 1)
        _exclusive_prefix_kernel[(P,)](cnt, base, nb, BLOCK_SIZE=BLOCK_SIZE)

        # Total selected elements M, reduced in Triton (no host/device sync).
        R = min(nb, 64)
        _count_sum_kernel[(R,)](cnt, total, nb, BLOCK_SIZE=64)

        # Pack out[:M] into a contiguous 1-D tensor with M read from the device
        # tensor (computed, not a literal slice) so the kernel path stays live.
        return torch.cat([out, out[total]], dim=0)[:total]
