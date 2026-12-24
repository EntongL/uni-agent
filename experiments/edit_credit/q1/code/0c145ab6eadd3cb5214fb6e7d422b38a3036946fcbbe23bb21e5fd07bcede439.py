import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_masked_select_kernel(
    x_ptr, out_ptr,
    B, H, W,
    BLOCK_SIZE: tl.constexpr,
):
    # Reproduce  masked_select(x * tril(ones_like(x)), tril(ones_like(x)).bool())
    # for a (B, H, W) tensor.  torch.tril lowers the last two dims, so element
    # (b, r, c) survives iff c <= r.  masked_select flattens the surviving
    # (B, H, W) elements in row-major order, so a surviving element lands at
    #     (b * H + r) * (W + 1) + c
    # (H <= W).  Enumerate all B*H*W (b, r, c) positions, keep the
    # lower-triangular ones, and scatter each into its exact masked_select
    # slot.  This yields a 1-D output of length B * W * (W + 1) / 2, identical
    # in shape and order to the golden.
    i = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = i < B * H * W

    c = i % W
    t = i // W
    r = t % H
    b = t // H

    keep = valid & (c <= r)

    x = tl.load(x_ptr + i, mask=keep, other=0.0)

    out_i = (b * H + r) * (W + 1) + c

    tl.store(out_ptr + out_i, x, mask=keep)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, mask_value: float):
        super().__init__()
        self.mask_value = mask_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        x = x.contiguous()

        total = B * (W * (W + 1)) // 2
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        if total > 0:
            BLOCK_SIZE = 256
            grid = (triton.cdiv(B * H * W, BLOCK_SIZE),)
            _tril_masked_select_kernel[grid](x, out, B, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
