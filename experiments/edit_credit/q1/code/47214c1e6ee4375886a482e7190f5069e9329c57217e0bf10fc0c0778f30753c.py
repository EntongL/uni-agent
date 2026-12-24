import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(X, Out, W, Wout, P, BLOCK: tl.constexpr):
    # grid over (batch*channels, width_out blocks)
    bc = tl.program_id(0)
    col = tl.program_id(1)
    b = bc // W  # not used directly; bc indexes batch*channels
    # input width is W, output width is Wout = W + 2*P
    cols = col * BLOCK + tl.arange(0, BLOCK)
    mask = cols < Wout
    # source index for replication: clamp cols - P to [0, W-1]
    src = tl.minimum(tl.maximum(cols - P, 0), W - 1)
    row_ptr = X + bc * W + src
    val = tl.load(row_ptr, mask=mask, other=0.0)
    tl.store(Out + bc * Wout + cols, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        x = x.contiguous()
        B, C, W = x.shape
        P = self.padding_size
        Wout = W + 2 * P
        out = torch.empty((B, C, Wout), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (B * C, triton.cdiv(Wout, BLOCK))
        _replication_pad1d_kernel[grid](x, out, W, Wout, P, BLOCK=BLOCK)
        return out
