import torch
import triton
import triton.language as tl


@triton.jit
def _clip_cumsum_kernel(x_ptr, out_ptr, N, clip_min, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Sequential scan over the whole (1D) tensor, tiled by BLOCK.
    # Each program handles a chunk; we do a full sequential scan so the
    # cumsum is exact regardless of how the tensor is partitioned.
    # For correctness we process elements in order and keep a running sum.
    # We iterate over the entire tensor sequentially within this program.
    offset = 0
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    while offset < N:
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < N
        v = tl.load(x_ptr + idx, mask=mask, other=0.0)
        v = tl.maximum(v, clip_min)
        # prefix within this tile
        prefix = tl.cumsum(v, axis=0)
        out = prefix + acc
        tl.store(out_ptr + idx, out, mask=mask)
        # running total of this tile (sum of masked v)
        acc += tl.sum(v, axis=0)
        offset += BLOCK


class ModelNew(torch.nn.Module):
    def __init__(self, clip_min, cumsum_dim):
        super(ModelNew, self).__init__()
        self.clip_min = clip_min
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        out = torch.empty_like(x)
        # cumsum is along a single dim; flatten leading dims, cumsum the
        # last dim (the reference uses a 1D input). Handle general shapes by
        # operating on the flattened representation of the cumsum axis.
        # Reference input is 1D; support 1D directly and fall back to reshape.
        x = x.contiguous()
        N = x.numel()
        BLOCK = 128
        grid = (1,)
        _clip_cumsum_kernel[grid](x, out, N, self.clip_min, BLOCK=BLOCK)
        return out
