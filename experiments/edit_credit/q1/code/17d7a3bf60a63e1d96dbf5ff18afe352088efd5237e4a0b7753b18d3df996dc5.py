import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    in_ptr,
    out_ptr,
    C,
    W,
    P,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    src = tl.load(in_ptr + row * W + offs, mask=mask, other=0.0)
    base = (row - P) * (W + 2 * P)
    for i in tl.static_range(2 * P + 1):
        dst = base + i
        if i < P:
            val = tl.load(in_ptr + row * W, mask=mask & (offs == 0), other=0.0)
        elif i < P + W:
            val = src
        else:
            val = tl.load(in_ptr + row * W + (W - 1), mask=mask & (offs == W - 1), other=0.0)
        tl.store(out_ptr + dst + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        B, C, W = x.shape
        P = self.padding_size
        out = torch.empty((B, C, W + 2 * P), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(W)
        _replication_pad1d_kernel[(B * C,)](
            x, out, C, W, P, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
