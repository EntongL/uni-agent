import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(
    X_ptr, OUT_ptr, N,
    min_value, mask_value,
    BLOCK: tl.constexpr, SUB: tl.constexpr,
):
    # One program handles a contiguous region of N of size BLOCK*SUB, processed
    # in SUB sub-tiles so the backend's local buffer (UB) stays small.
    # Row-major identity: a valid element's global compact index is
    #   base + (flat // N) + (flat % N) = base + (flat % N)   (flat < base+N)
    # where base = program_id * (BLOCK*SUB).
    b0 = tl.program_id(0) * (BLOCK * SUB)
    offs_s = tl.arange(0, SUB)
    offs_b = tl.arange(0, BLOCK)
    run = 0
    for s in range(SUB):
        b = b0 + s * BLOCK
        flat = b + offs_b * N + offs_s
        flat_mask = flat < N
        x = tl.load(X_ptr + flat, mask=flat_mask, other=0.0)
        xc = tl.maximum(x, min_value)
        sel = (xc == mask_value) & flat_mask
        valid = sel.to(tl.int32).reshape(BLOCK * SUB)
        c = tl.cumsum(valid, axis=0)
        rank = c - 1
        out_idx = b + flat.reshape(BLOCK * SUB) % N
        m2 = sel.reshape(BLOCK * SUB) & (rank > 0)
        tl.store(OUT_ptr + out_idx, xc.reshape(BLOCK * SUB), mask=m2)
        run += tl.sum(valid, axis=0)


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

        SUB = 16
        BLOCK = 64
        TILE = SUB * BLOCK  # 1024
        grid = (triton.cdiv(N, TILE),)
        _clamp_min_masked_select_kernel[grid](
            x_flat, out, N,
            self.min_value, self.mask_value,
            BLOCK=BLOCK, SUB=SUB,
        )
        return out
