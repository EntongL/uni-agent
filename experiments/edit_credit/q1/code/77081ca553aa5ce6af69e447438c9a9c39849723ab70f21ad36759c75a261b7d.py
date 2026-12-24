import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    in_ptr,
    out_ptr,
    W,
    P,
    OUT_W,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < OUT_W
    # source index for each output column, clamped to [0, W-1]
    src_idx = tl.maximum(tl.minimum(offs - P, W - 1), 0)
    src = tl.load(in_ptr + row * W + src_idx, mask=mask, other=0.0)
    tl.store(out_ptr + row * OUT_W + offs, src, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        B, C, W = x.shape
        P = self.padding_size
        OUT_W = W + 2 * P
        out = torch.empty((B, C, OUT_W), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(OUT_W)
        _replication_pad1d_kernel[(B * C,)](
            x, out, W, P, OUT_W, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
