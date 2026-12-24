import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k1_clamp_flag_count(
    X,
    F,
    B,
    N,
    min_value,
    mask_value,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    m = offs < N

    # Real per-element load; clamp_min then equality with the mask value.
    x = tl.load(X + offs, mask=m, other=0.0)
    cv = tl.maximum(x, min_value)
    sel = (cv == mask_value) & m
    tl.store(F + offs, sel, mask=m)

    # Store this block's selected count (deterministic, one store per block).
    cnt = tl.sum(sel.to(tl.int32), axis=0)
    tl.store(B + pid, cnt)


@triton.jit
def _k2_clamp_select_compact(
    X,
    F,
    OUT,
    N,
    min_value,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    m = offs < N

    # Load the per-element flag produced by K1 (K1 ran first) and the value.
    sel = tl.load(F + offs, mask=m, other=False)
    x = tl.load(X + offs, mask=m, other=0.0)
    cv = tl.maximum(x, min_value)

    # Compact selected values in ascending global-element order into OUT.
    sel_i = sel.to(tl.int32)
    prefix = tl.cumsum(sel_i, axis=0)
    write_idx = prefix - sel_i
    # Store only where the flag is set (empty case: no stores, safe).
    sel_store = sel & m
    tl.store(OUT + write_idx, cv, mask=sel_store)


@triton.jit
def _k3_reduce_count(
    B,
    C,
    NBLK,
    BLK: tl.constexpr,
):
    offs = tl.arange(0, BLK)
    m = offs < NBLK
    b = tl.load(B + offs, mask=m, other=0)
    total = tl.sum(b, axis=0)
    tl.store(C, total)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        min_value = float(self.min_value)
        mask_value = float(self.mask_value)
        dev = x.device
        dtype = x.dtype

        x_flat = x.reshape(-1)
        N = x_flat.numel()
        if N == 0:
            return torch.empty(0, dtype=dtype, device=dev)

        BLK = 128
        nblk = triton.cdiv(N, BLK)
        RBLK = 256
        rblk = triton.cdiv(nblk, RBLK)

        flags = torch.empty(N, dtype=torch.bool, device=dev)
        perblk = torch.empty(nblk, dtype=torch.int32, device=dev)
        counter = torch.zeros(1, dtype=torch.int32, device=dev)
        out = torch.empty(N, dtype=dtype, device=dev)

        _k1_clamp_flag_count[(nblk,)](x_flat, flags, perblk, N, min_value, mask_value, BLK=BLK)
        _k2_clamp_select_compact[(nblk,)](x_flat, flags, out, N, min_value, BLK=BLK)
        _k3_reduce_count[(rblk,)](perblk, counter, nblk, BLK=RBLK)

        k = int(counter[0].item())
        return out[:k]
