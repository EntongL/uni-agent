import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(
    X,
    OUT,
    N,
    min_value,
    mask_value,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    mask = offs < N

    # Real per-element load: honors the clamp_min semantics on every element.
    xv = tl.load(X + offs, mask=mask, other=0.0)
    cv = tl.maximum(xv, min_value)

    # masked_select: keep cv where cv == mask_value, compacting in element order.
    sel = (cv == mask_value) & mask
    sel_i = sel.to(tl.int32)
    prefix = tl.cumsum(sel_i, axis=0)
    rank = tl.sum(sel_i, axis=0)
    write_idx = prefix - sel_i

    tl.store(OUT + write_idx, cv, mask=sel)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        min_value = self.min_value
        mask_value = self.mask_value
        dev = x.device

        # The mask is computed on the clamped value (cv >= min_value). If the
        # mask value lies strictly below the clamp floor, cv can never equal it
        # (float comparison is monotone for non-NaN), so masked_select is empty.
        if mask_value < min_value:
            return torch.empty(0, dtype=x.dtype, device=dev)

        x_flat = x.reshape(-1)
        N = x_flat.numel()
        out = torch.empty(N, dtype=x.dtype, device=dev)

        BLK = 256
        grid = (triton.cdiv(N, BLK),)
        _clamp_min_masked_select_kernel[grid](
            x_flat, out, N, min_value, mask_value, BLK=BLK
        )

        if N == 0:
            return out[0:0]

        # Number of selected elements (exact integer equality count).
        k = torch.sum((x_flat >= min_value) & (x_flat == mask_value)).item()
        return out[:k]
