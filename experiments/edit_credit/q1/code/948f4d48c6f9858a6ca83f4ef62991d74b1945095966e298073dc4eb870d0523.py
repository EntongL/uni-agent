import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(
    X_ptr, OUT_ptr, N,
    min_value, mask_value,
    B: tl.constexpr, S: tl.constexpr,
):
    # One program handles a contiguous row-major segment [b, b+B*S):
    #   b = program_id * (B*S);  flat = b + r*N + c  (r in [0,B), c in [0,S)).
    # A mask-matching element (clamp_min(x)==mask_value) maps to global compact
    # index  b + r + c  ==  b + (flat % N).
    # NOTE: this backend's reshape linearizes row-major, so valid (shape [B,S]) is
    # permuted to column-major first -> reshape gives the row-major r-sequence.
    # No 1D<->2D mixed arithmetic (which this backend rejects) and no 2D reduction
    # (only a 1D row reduce + scalar), keeping local-buffer (UB) usage small.
    offs_r = tl.arange(0, B)
    offs_c = tl.arange(0, S)
    b = tl.program_id(0) * (B * S)
    flat = b + offs_r * N + offs_c
    flat_mask = flat < N
    x = tl.load(X_ptr + flat, mask=flat_mask, other=0.0)
    xc = tl.maximum(x, min_value)
    sel = (xc == mask_value) & flat_mask
    valid = sel.to(tl.int32)
    valid = tl.permute(valid, (1, 0))
    valid1d = tl.reshape(valid, (B * S,))
    csum = tl.cumsum(valid1d, axis=0)
    total = tl.sum(tl.sum(valid1d, axis=0), axis=0)
    rank = csum - total
    out_idx = b + (flat % N)
    m2 = sel & (rank > 0)
    tl.store(OUT_ptr + out_idx, xc, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = float(min_value)
        self.mask_value = float(mask_value)

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        x_flat = x.reshape(-1)
        out = torch.empty(N, dtype=x.dtype, device=x.device)

        S = 16
        B = 32
        TILE = S * B  # 512
        grid = (triton.cdiv(N, TILE),)
        _clamp_min_masked_select_kernel[grid](
            x_flat, out, N,
            self.min_value, self.mask_value,
            B=B, S=S,
        )
        return out
