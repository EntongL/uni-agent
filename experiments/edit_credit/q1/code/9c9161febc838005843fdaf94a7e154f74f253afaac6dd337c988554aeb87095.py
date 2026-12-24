import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(X, Out,
                              W, Wout, P,
                              BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    w0 = tl.program_id(1) * BLOCK_SIZE
    offs = w0 + tl.arange(0, BLOCK_SIZE)
    mask = offs < Wout
    # replicate edge values on both sides
    src = tl.maximum(tl.minimum(offs - P, W - 1), 0)
    xptr = X + row * W + src
    val = tl.load(xptr, mask=mask)
    optr = Out + row * Wout + offs
    tl.store(optr, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        B, C, W = x.shape
        P = self.padding_size
        Wout = W + 2 * P
        out = torch.empty((B, C, Wout), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        rows = B * C
        grid = (rows, triton.cdiv(Wout, BLOCK_SIZE))
        _replication_pad1d_kernel[grid](x, out, W, Wout, P, BLOCK_SIZE=BLOCK_SIZE)
        return out
