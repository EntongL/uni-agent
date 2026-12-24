import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_cumsum_kernel(X_ptr, OUT_ptr,
                        B, C, H, W,
                        BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // W
    w = pid % W

    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < H

    # Initialize product to 1.0
    p = tl.full((BLOCK_H,), 1.0, dtype=X_ptr.dtype.element_ty)

    # Loop over channels, multiply into p
    for c in tl.range(0, C):
        # Load x[b, c, h, w] for all h: shape (BLOCK_H,)
        x_ptrs = X_ptr + (b * C + c) * (H * W) + offs_h * W + w
        x_h = tl.load(x_ptrs, mask=mask_h, other=1.0)
        p = p * x_h

    # cumsum over h (inclusive): shape (BLOCK_H,)
    cum_p = tl.cumsum(p, 0)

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

        grid = (B * W,)
        _prod_cumsum_kernel[grid](x, out, B, C, H, W,
                                  BLOCK_H=BLOCK_H)
        return out
