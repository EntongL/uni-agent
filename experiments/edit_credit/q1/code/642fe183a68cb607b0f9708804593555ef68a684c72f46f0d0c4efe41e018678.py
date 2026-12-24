import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(
    X, FLAGS, COUNTS, OUT, N, min_value, mask_value, BLK: tl.constexpr,
):
    # One program per contiguous block of BLK global elements.
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    m = offs < N

    # Clamp the real input at the minimum, then form the boolean mask that
    # marks exactly the elements equal to the mask value (post-clamp).
    x = tl.load(X + offs, mask=m, other=0.0)
    cv = tl.maximum(x, min_value)
    sel = (cv == mask_value) & m

    # Rank each selected element within its block (block-local, no cross-block
    # reduction needed).  The per-block total and the running count prefix are
    # gathered by the host, so a selected element lands at
    # (elements selected in all earlier blocks) + (its intra-block rank).
    rank = tl.cumsum(sel, 0) - 1
    cnt = tl.sum(sel, 0)
    tl.store(FLAGS + offs, sel, mask=m)
    tl.store(COUNTS + pid, cnt)
    pos = tl.where(sel, rank, 0)
    tl.store(OUT + pos, cv, mask=sel)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        dev = x.device
        dtype = x.dtype
        N = x.numel()
        min_value = float(self.min_value)
        mask_value = float(self.mask_value)

        BLK = 128
        nblk = triton.cdiv(N, BLK)

        flags = torch.empty(N, dtype=torch.bool, device=dev)
        counts = torch.empty(nblk, dtype=torch.int32, device=dev)
        out = torch.empty(N, dtype=dtype, device=dev)

        _clamp_min_masked_select_kernel[(nblk,)](
            x, flags, counts, out, N, min_value, mask_value, BLK=BLK,
        )

        # masked_select returns the selected values in ascending global order:
        # block 0's selections first, then block 1's, and so on.  The block-local
        # scatter above already places each block's values contiguously inside
        # OUT, so concatenating the per-block segments yields the global order.
        per_block = counts.to(torch.int64)
        start = torch.cumsum(per_block, 0) - per_block
        total = int(per_block.sum().item())
        if total == 0:
            return out[:0]
        if nblk == 1:
            return out[:total]
        parts = []
        for b in range(nblk):
            s = int(start[b].item())
            c = int(per_block[b].item())
            if c:
                parts.append(out[s:s + c])
        return torch.cat(parts)
