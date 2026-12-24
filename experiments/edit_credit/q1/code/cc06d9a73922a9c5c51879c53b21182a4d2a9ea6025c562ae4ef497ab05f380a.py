import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_select(x_ptr, out_ptr, nblocks, N, min_value, mask_value, BLOCK_SIZE: tl.constexpr):
    # One fused kernel: apply the lower-bound clamp (tl.maximum) and compact the
    # elements equal to mask_value into a contiguous prefix, preserving order.
    #
    # Canonical elementwise launch: a fixed grid of 256 programs, each striding
    # through its assigned tiles with tl.num_programs(0). Each tile is one
    # contiguous 1024-element block handled wholly inside one program, so the
    # compaction offset is a running total of earlier tiles' counts (intra-block
    # only, no cross-program dependency); tiles run in ascending index order so
    # element order is preserved.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = 0
    for i in range(pid, nblocks, nprog):
        offs = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        m = offs < N
        x = tl.load(x_ptr + offs, mask=m, other=float('nan'))
        x = tl.maximum(x, min_value)
        keep = (x == mask_value)
        tl.store(out_ptr + (base + tl.arange(0, BLOCK_SIZE)), x, mask=keep)
        base = base + tl.sum(keep.to(tl.int32))


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        dev = x.device
        BLOCK = 1024
        nblocks = (N + BLOCK - 1) // BLOCK
        out = torch.empty((N,), dtype=x.dtype, device=dev)
        _clamp_min_select[(256,)](x, out, nblocks, N, self.min_value, self.mask_value,
                                  BLOCK_SIZE=BLOCK)
        total = (out == self.mask_value).sum()
        return out[:total]
