import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(
    X,
    Y,
    L,
    Lp,
    PAD: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    # Each program handles one full (b, c) row of length L -> Lp (= L + 2*PAD).
    # Layout: out[0:PAD]=0, out[PAD:PAD+L]=relu(in), out[PAD+L:Lp]=0
    pid = tl.program_id(0)
    r = tl.arange(0, BLOCK_L)

    # Interior: out[r + PAD] = relu(in[r]) for r in [0, L)
    in_mask = r < L
    vals = tl.load(X + pid * L + r, mask=in_mask, other=0.0)
    vals = tl.maximum(vals, 0.0)
    tl.store(Y + pid * Lp + r + PAD, vals, mask=in_mask)

    # Left pad: out[0 .. PAD-1] = 0
    lp = tl.arange(0, PAD)
    tl.store(Y + pid * Lp + lp, 0.0)

    # Right pad: out[PAD+L .. Lp-1] = 0
    rp = tl.arange(0, PAD)
    tl.store(Y + pid * Lp + PAD + L + rp, 0.0)


def _ceil_pow2(n: int) -> int:
    # Smallest power of two >= n, guaranteed >= 16, computed without max()/min().
    p = 16
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        PAD = 2
        Lp = L + 2 * PAD
        out = torch.empty((B, C, Lp), device=x.device, dtype=x.dtype)
        rows = B * C
        if rows > 0:
            BLOCK_L = _ceil_pow2(L)
            _relu_pad1d_kernel[(rows,)](x, out, L, Lp, PAD=PAD, BLOCK_L=BLOCK_L)
        return out
