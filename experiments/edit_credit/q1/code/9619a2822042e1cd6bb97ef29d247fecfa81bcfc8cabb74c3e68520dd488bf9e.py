import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reduce each (b, c) row of a (B, C, W) tensor to its mean over W.
# W <= TILE (a compile-time power of two chosen host-side as next_pow2(W)).
# Accumulate in fp32 to match nn.AdaptiveAvgPool1d numerics.
@triton.jit
def _avgpool_row_single_kernel(
    x_ptr,      # input (B, C, W) contiguous
    out_ptr,    # output (rows,) contiguous, element dtype same as x
    W,          # runtime width
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, TILE)
    base = row * W
    blk = tl.load(x_ptr + base + offs, mask=(offs < W), other=0.0)
    acc = tl.sum(blk.to(tl.float32), axis=0)
    mean = acc / tl.cast(W, tl.float32)
    out_ptr[row] = mean.to(out_ptr.dtype.element_ty)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, W = x.shape
        x = x.contiguous()
        rows = B * C
        TILE = triton.next_power_of_2(int(W))
        out2d = torch.empty((rows,), device=x.device, dtype=x.dtype)
        _avgpool_row_single_kernel[(rows,)](x, out2d, W, TILE=TILE)
        return out2d.view(B, C, 1, 1)
