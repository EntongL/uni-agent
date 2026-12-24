import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(
    X,
    Y,
    B,
    C,
    L,
    Lp,
    PAD,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    row = tl.arange(0, BLOCK_L)
    base_in = X + pid * L
    base_out = Y + pid * Lp
    in_mask = row < L
    vals = tl.load(base_in + row, mask=in_mask, other=0.0)
    vals = tl.maximum(vals, 0.0)
    out_idx = row + PAD
    out_mask = out_idx < Lp
    tl.store(base_out + out_idx, vals, mask=in_mask & out_mask)
    left_mask = row < PAD
    tl.store(base_out + row, 0.0, mask=left_mask)
    right_idx = L + row
    right_mask = right_idx < Lp
    tl.store(base_out + right_idx, 0.0, mask=right_mask)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        PAD = 2
        Lp = L + 2 * PAD
        out = torch.empty((B, C, Lp), device=x.device, dtype=x.dtype)
        rows = B * C
        BLOCK_L = _next_pow2(max(L, Lp, PAD))
        if rows > 0:
            _relu_pad1d_kernel[(rows,)](
                x, out, B, C, L, Lp, PAD, BLOCK_L=BLOCK_L
            )
        return out
