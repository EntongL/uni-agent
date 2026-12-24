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
    flat = offs_b[:, None] * N + offs_t[None, :]
    flat_mask = flat < N
    x = tl.load(X_ptr + flat, mask=flat_mask, other=0.0)
    xc = tl.maximum(x, min_value)
    sel = (xc == mask_value) & flat_mask
    valid = sel.to(tl.int32).reshape(BLOCK * TILE)
    c = tl.cumsum(valid, axis=0)
    rank = c - 1
    # out_idx[k] = base + (flat[k] // N) + (flat[k] % N) = base + flat[k] % N
    out_idx = flat.reshape(BLOCK * TILE) % N
    m2 = sel.reshape(BLOCK * TILE) & (rank > 0)
    tl.store(OUT_ptr + out_idx, xc.reshape(BLOCK * TILE), mask=m2)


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
