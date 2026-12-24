import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_cumsum_kernel(X_ptr, OUT_ptr,
                        B, C, H, W,
                        BLOCK_H: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // W
    w = pid % W

    offs_h = tl.arange(0, BLOCK_H)
    offs_c = tl.arange(0, BLOCK_C)

    mask_h = offs_h < H
    mask_c = offs_c < C
    mask_2d = mask_h[None, :] & mask_c[:, None]

    # Load x[b, c, h, w] for all c, h: shape (BLOCK_C, BLOCK_H)
    # X layout: (B, C, H, W), stride: (C*H*W, H*W, W, 1)
    x_ptrs = X_ptr + (b * C + offs_c[:, None]) * (H * W) + offs_h[None, :] * W + w
    x_tile = tl.load(x_ptrs, mask=mask_2d, other=0.0)

    # For prod, we need to handle masked-out channels: use 1.0 as identity
    # Re-load with other=1.0 for prod correctness
    x_tile_prod = tl.load(x_ptrs, mask=mask_2d, other=1.0)

    # prod over channels (axis 0): shape (BLOCK_H,)
    p = tl.prod(x_tile_prod, axis=0)

    # cumsum over h (inclusive): shape (BLOCK_H,)
    cum_p = tl.cumsum(p, axis=0)

    # Store to OUT: shape (B, 1, H, W), out[b, 0, h, w]
    out_ptrs = OUT_ptr + b * (H * W) + offs_h * W + w
    tl.store(out_ptrs, cum_p, mask=mask_h)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)

        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_C = triton.next_power_of_2(C)

        grid = (B * W,)
        _prod_cumsum_kernel[grid](x, out, B, C, H, W,
                                  BLOCK_H=BLOCK_H, BLOCK_C=BLOCK_C)
        return out
