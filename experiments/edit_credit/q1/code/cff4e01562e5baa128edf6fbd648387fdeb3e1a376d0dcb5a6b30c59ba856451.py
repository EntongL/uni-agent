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
    BLOCK: tl.constexpr,
):
    # Each program handles one padded column j of length CB = B*C.
    # For a contiguous (B, C, W) tensor the elements of a single column form a
    # contiguous block of length CB at offset j*CB, so the source read is a
    # simple contiguous load (no division / modulo needed).
    j = tl.program_id(0)
    offs = tl.arange(0, BLOCK)

    if j < W:
        # interior: padded column j copies source column j
        v = tl.load(x_ptr + j * CB + offs)
    elif j < Wp - W:
        # left edge: replicate source column 0
        v = tl.load(x_ptr + offs)
    else:
        # right edge: replicate source column W-1
        v = tl.load(x_ptr + (W - 1) * CB + offs)

    tl.store(out_ptr + j * CB + offs, v)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        B, C, W = x.shape
        p = self.padding_size
        Wp = W + 2 * p
        out = torch.empty((B, C, Wp), device=x.device, dtype=x.dtype)
        CB = B * C
        _replication_pad1d_kernel[(Wp,)](x, out, W, Wp, CB, BLOCK=CB)
        return out
