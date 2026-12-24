import torch
import torch.nn as nn
import triton
import triton.language as tl


# Kernel 1: one program per BLOCK.  Per-program work only (no cross-program
# synchronisation): clamp_min + mask, block-local survivor scatter into
# out[pid*BLOCK + local_rank], and per-block survivor count into cnt[pid].
@triton.jit
def _select_clamp_kernel(
    x_ptr,
    out_ptr,
    cnt_ptr,
    n_elem,
    min_value,
    mask_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))
    xc = tl.maximum(x, min_value)
    sel = (xc == mask_value) & mask
    tl.store(cnt_ptr + pid, tl.sum(sel.to(tl.int32)))
    r = tl.cumsum(sel.to(tl.int32), 0) - 1
    tl.store(out_ptr + pid * BLOCK_SIZE + r, xc, mask=sel)


# Kernel 2: single program over the full (small) element range.  Computes the
# exclusive prefix-sum (global survivor index) for every element and scatters
# its survivor value into out[global_idx] in parallel (no scalar loop, no
# cross-program dependence).  Writes total survivors to total_ptr[0].
@triton.jit
def _scan_and_gather_kernel(
    x_ptr,
    out_ptr,
    total_ptr,
    n_elem,
    min_value,
    mask_value,
    NB: tl.constexpr,
):
    i = tl.arange(0, NB)
    emask = i < n_elem
    x = tl.load(x_ptr + i, mask=emask, other=float("-inf"))
    xc = tl.maximum(x, min_value)
    sel = (xc == mask_value) & emask
    idx = tl.cumsum(sel.to(tl.int32), 0) - 1
    tl.store(out_ptr + idx, xc, mask=sel)
    tl.store(total_ptr, tl.sum(sel.to(tl.int32)))


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value
        self.BS = 1024
        self.NB = 1024

    def forward(self, x):
        n_elem = x.numel()
        device = x.device
        nblocks = (n_elem + self.BS - 1) // self.BS
        out = torch.empty(n_elem, dtype=x.dtype, device=device)
        cnt = torch.empty(nblocks, dtype=torch.int32, device=device)
        total = torch.empty(1, dtype=torch.int32, device=device)
        _select_clamp_kernel[(nblocks,)](
            x, out, cnt, n_elem, self.min_value, self.mask_value,
            BLOCK_SIZE=self.BS,
        )
        _scan_and_gather_kernel[(1,)](
            x, out, total, n_elem, self.min_value, self.mask_value,
            NB=self.NB,
        )
        # Host int slice; the slice itself does not synchronise the GPU.
        return out[: int(total[0].item())]
