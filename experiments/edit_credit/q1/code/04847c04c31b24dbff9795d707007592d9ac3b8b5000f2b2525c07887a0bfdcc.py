import torch
import triton
import triton.language as tl


@triton.jit
def _square_amax_kernel(X_ptr, OUT_ptr, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X_ptr + offsets, mask=mask)
    x_sq = x * x
    # Local max within this block
    local_max = tl.max(tl.where(mask, x_sq, float('-inf')))
    # Atomic max to global output
    tl.atomic_max(OUT_ptr, local_max)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_shape = x.shape
        total_elements = x.numel()
        x_contig = x.contiguous()
        # Output scalar tensor initialized to -inf (but we need proper dtype)
        # amax of squares is always >= 0, so init to a very negative value
        out = torch.full((1,), float('-inf'), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        num_blocks = triton.cdiv(total_elements, BLOCK_SIZE)
        _square_amax_kernel[(num_blocks,)](x_contig, out, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        # Return as 0-dim scalar tensor to match torch.amax output shape
        return out[0]
