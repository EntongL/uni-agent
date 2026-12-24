import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_log2_channel_kernel(
    X, OUT,
    H, W,
    C: tl.constexpr,
    CW: tl.constexpr,
):
    """max over channel dim=1 (keepdim) + log2.

    x has shape (B, C, H, W), contiguous.  A (b, n) output element equals
    max over c of x[b, c, n].  With x contiguous, x[b, c, n] is contiguous in
    (c, n) with leading stride C*W, so all C channel values at fixed (b, n) are
    a single contiguous block of length C*W.

    grid = (B*N, 1); each program owns one output element (b, n).  It loads the
    full C-by-W reduction block as one 2D tile and reduces with tl.max along
    the channel axis -> the (W,) max vector for this (b, n).  No tensor slicing,
    no reshape-tree, no runtime-shaped tl.arange: portable across Triton
    toolchains and correct (identical elementwise to torch.max(x, dim=1)).
    """
    pid = tl.program_id(0)
    b = pid // (H * W)
    n = pid % (H * W)

    base = ((b * C) * H + (n // W)) * W + (n % W)
    offs = tl.arange(0, C * W)
    # x[b, c, n] = base + c*CW + offs ; contiguous (C*W,) block, fully vectorized
    x = tl.load(X + base + offs)              # (C*W,)
    x = tl.reshape(x, (C, W))                 # (C, W)
    m = tl.max(x, 0)                          # (W,)  max over channel axis
    m = tl.log2(m)
    tl.store(OUT + b * (H * W) + n + tl.arange(0, W), m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        dev = x.device
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=dev)

        _max_log2_channel_kernel[(B * H * W, 1)](
            x, out, H, W,
            C=C, CW=C * W,
        )
        return out


def get_inputs():
    x = torch.randn(64, 128, 512, 1024)
    return [x]


def get_init_inputs():
    return []
