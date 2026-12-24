import torch
import triton
import triton.language as tl


@triton.jit
def _floor_max_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Single program reduces the whole (flattened) tensor to max(floor(x)).
    x_ptr = X
    running_max = tl.full((), float("-inf"), tl.float32)
    for _start in tl.range(0, N, BLOCK_SIZE):
        offs = _start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        vals = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))
        fv = tl.floor(vals)
        tile_max = tl.max(tl.where(mask, fv, float("-inf")), 0)
        running_max = tl.maximum(running_max, tile_max)
    tl.store(OUT, running_max)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        _floor_max_kernel[(1,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
