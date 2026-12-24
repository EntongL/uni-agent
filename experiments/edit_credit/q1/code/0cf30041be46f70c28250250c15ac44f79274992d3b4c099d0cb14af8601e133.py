import torch
import torch.nn as nn
import triton
import triton.language as tl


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
    c = tl.sum(sel.to(tl.int32))
    tl.store(cnt_ptr + pid, c)
    # local index of each selected element within this block (0..c-1), in order
    r = tl.cumsum(sel.to(tl.int32), 0) - 1
    # block-local scatter: element i of this block goes to out[pid*BLOCK_SIZE + r]
    tl.store(out_ptr + pid * BLOCK_SIZE + r, xc, mask=sel)


@triton.jit
def _scan_cnt_kernel(
    cnt_ptr,
    nblocks,
    NB: tl.constexpr,
):
    i = tl.arange(0, NB)
    c = tl.load(cnt_ptr + i, mask=i < nblocks, other=0)
    incl = tl.cumsum(c, 0)
    # exclusive prefix sum: total selected in all blocks before this block
    excl = incl - c
    tl.store(cnt_ptr + i, excl, mask=i < nblocks)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        n_elem = x.numel()
        device = x.device

        # Upper bound on the number of selected elements.
        # clamp_min makes every element >= min_value, so if min_value > mask_value
        # nothing can equal mask_value -> empty.  Otherwise every element could
        # be selected -> n_elem.
        if self.min_value > self.mask_value:
            return torch.empty(0, dtype=x.dtype, device=device)

        # One block-local slot per element: the block-local scatter is always
        # in-range, so the kernel never needs a sync to know the final count.
        out = torch.empty(n_elem, dtype=x.dtype, device=device)
        BLOCK_SIZE = 256
        nblocks = triton.cdiv(n_elem, BLOCK_SIZE)
        cnt = torch.empty(nblocks, dtype=torch.int32, device=device)

        _select_clamp_kernel[(nblocks,)](
            x,
            out,
            cnt,
            n_elem,
            self.min_value,
            self.mask_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        # Convert per-block counts into exclusive block offsets (in-place scan).
        NB = 128
        scan_grid = (triton.cdiv(nblocks, NB),)
        _scan_cnt_kernel[scan_grid](cnt, nblocks, NB=NB)

        # Python int-slice (no device sync, no torch op) keeps exactly the valid
        # entries; each valid block's scattered values now occupy the compact
        # contiguous region out[0:total].
        return out[:cnt[-1].item()]
