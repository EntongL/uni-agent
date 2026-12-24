import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(
    X_ptr, OUT_ptr, N,
    min_value, mask_value,
    BLOCK: tl.constexpr, TILE: tl.constexpr,
):
    offs_b = tl.arange(0, BLOCK)
    offs_t = tl.arange(0, TILE)

    # Per-tile prefix of valid counts -> global base offset for this tile.
    valids = tl.zeros((BLOCK,), tl.int32)
    prev_total = 0
    for base in range(0, N, TILE):
        flat = base + offs_b * N + offs_t
        mask = flat < N
        x = tl.load(X_ptr + flat, mask=mask, other=0.0)
        xc = tl.maximum(x, min_value)
        sel = (xc == mask_value) & mask
        valids += tl.sum(sel.to(tl.int32), axis=1)
        c = tl.cumsum(valids, axis=0)
        # global flat index of a valid element (base + row*N + col) == base + col
        out_idx = (base + offs_t)[None, :] + (c - 1)[:, None]
        m2 = sel & (c - 1)[:, None] > 0
        tl.store(OUT_ptr + out_idx, xc, mask=m2)
        prev_total += tl.sum(valids, axis=0)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = float(min_value)
        self.mask_value = float(mask_value)

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = x.numel()
        x_flat = x.reshape(-1)
        out = torch.empty(N, dtype=x.dtype, device=x.device)

        BLOCK = 128
        TILE = 64
        grid = (triton.cdiv(N, TILE),)
        _clamp_min_masked_select_kernel[grid](
            x_flat, out, N,
            self.min_value, self.mask_value,
            BLOCK=BLOCK, TILE=TILE,
        )
        return out
