import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_sigmoid_kernel(X, OUT, total_elems, BLOCK_SIZE: tl.constexpr):
    # One program per BLOCK_SIZE chunk over the flattened tensor.
    block_offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < total_elems
    x = tl.load(X + block_offsets, mask=mask)
    # SiLU(x) = x * sigmoid(x)
    silu = x * tl.sigmoid(x)
    # Final op: Sigmoid(SiLU(x))
    out = tl.sigmoid(silu)
    tl.store(OUT + block_offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        total_elems = x.numel()
        BLOCK_SIZE = 1024
        n_blocks = triton.cdiv(total_elems, BLOCK_SIZE)
        _silu_sigmoid_kernel[(n_blocks,)](x, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out
