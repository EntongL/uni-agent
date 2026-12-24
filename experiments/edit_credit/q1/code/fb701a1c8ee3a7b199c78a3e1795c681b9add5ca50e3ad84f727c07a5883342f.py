import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(x_ptr, out_ptr, W, P,
                              BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    out_ptr_row = out_ptr + row * (W + 2 * P)
    for i in range(0, W + 2 * P, BLOCK_SIZE):
        o = i + offs
        src = tl.where(o < P, 0, tl.where(o >= P + W, W - 1, o - P))
        m = o < (W + 2 * P)
        v = tl.load(x_ptr + row * W + src, mask=m)
        tl.store(out_ptr_row + o, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        B, C, W = x.shape
        P = self.padding_size
        out = torch.empty((B, C, W + 2 * P), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (B * C, triton.cdiv(W + 2 * P, BLOCK_SIZE))
        _replication_pad1d_kernel[grid](x, out, W, P, BLOCK_SIZE=BLOCK_SIZE)
        return out
