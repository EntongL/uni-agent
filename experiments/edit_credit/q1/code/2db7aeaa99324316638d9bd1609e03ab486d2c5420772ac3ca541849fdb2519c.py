import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_cumsum_kernel(X_ptr, OUT_ptr,
                        B, C, H, W,
                        BLOCK_H: tl.constexpr,
                        BLOCK_W: tl.constexpr,
                        BLOCK_C: tl.constexpr):
    pid_b = tl.program_id(0)

    h_offsets = tl.arange(0, BLOCK_H)
    w_offsets = tl.arange(0, BLOCK_W)
    c_offsets = tl.arange(0, BLOCK_C)

    # Load x[b, c, h, w] as (BLOCK_C, BLOCK_H, BLOCK_W)
    # X shape: (B, C, H, W), contiguous
    # offset = (b*C + c)*H*W + h*W + w
    x_ptrs = X_ptr + (pid_b * C + c_offsets[:, None, None]) * H * W \
                    + h_offsets[None, :, None] * W \
                    + w_offsets[None, None, :]

    mask_c = c_offsets[:, None, None] < C
    mask_h = h_offsets[None, :, None] < H
    mask_w = w_offsets[None, None, :] < W
    mask = mask_c & mask_h & mask_w

    x_tile = tl.load(x_ptrs, mask=mask, other=0.0)

    # Product over C (axis 0)
    # Set out-of-bounds channels to 1 so they don't affect the product
    x_tile = tl.where(mask_c, x_tile, 1.0)
    prod_acc = tl.prod(x_tile, axis=0)  # (BLOCK_H, BLOCK_W)

    # Cumsum over H (axis 0)
    cumsum_acc = tl.cumsum(prod_acc, axis=0)  # (BLOCK_H, BLOCK_W)

    # Store to OUT[b, 0, h, w]
    out_ptrs = OUT_ptr + pid_b * H * W + h_offsets[:, None] * W + w_offsets[None, :]
    out_mask = (h_offsets[:, None] < H) & (w_offsets[None, :] < W)
    tl.store(out_ptrs, cumsum_acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x_contig = x.contiguous()
        out = torch.empty((B, 1, H, W), dtype=x_contig.dtype, device=x_contig.device)

        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_W = triton.next_power_of_2(W)
        BLOCK_C = triton.next_power_of_2(C)

        grid = (B,)
        _prod_cumsum_kernel[grid](
            x_contig, out,
            B, C, H, W,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
            BLOCK_C=BLOCK_C,
        )
        return out
