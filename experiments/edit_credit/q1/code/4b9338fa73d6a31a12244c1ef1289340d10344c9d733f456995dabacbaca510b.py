import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr,
    out_ptr,
    W,
    Wp,
    CB,
    CW,
    CWp,
    BLOCK: tl.constexpr,
):
    j = tl.program_id(0)  # padded column index
    # full padded column j is a contiguous block of length CB
    oidx = j * CB + tl.arange(0, BLOCK)

    if j < W:
        # interior: padded column j maps to source column j (contiguous copy)
        v = tl.load(x_ptr + j * CB + tl.arange(0, BLOCK))
    elif j < Wp - W:
        # left edge: replicate source column 0
        v = tl.load(x_ptr + tl.arange(0, BLOCK))
    else:
        # right edge: replicate source column W-1
        v = tl.load(x_ptr + (W - 1) * CB + tl.arange(0, BLOCK))

    tl.store(out_ptr + oidx, v)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        B, C, W = x.shape
        p = self.padding_size
        Wp = W + 2 * p
        out = torch.empty((B, C, Wp), device=x.device, dtype=x.dtype)
        CB = C * B
        _replication_pad1d_kernel[(Wp,)](
            x, out, W, Wp, CB, W * C, Wp * C, BLOCK=CB,
        )
        return out
