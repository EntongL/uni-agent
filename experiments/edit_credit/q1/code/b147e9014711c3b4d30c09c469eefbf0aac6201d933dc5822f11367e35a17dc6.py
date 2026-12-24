import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_cumsum_kernel(X_ptr, OUT_ptr,
                        B, C, H, W,
                        BLOCK_H: tl.constexpr,
                        BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)

    h_offsets = tl.arange(0, BLOCK_H)
    w_offsets = tl.arange(0, BLOCK_W)

    mask_h = h_offsets < H
    mask_w = w_offsets < W
    mask_2d = mask_h[:, None] & mask_w[None, :]

    base_ptr = X_ptr + pid_b * C * H * W

    # Load first channel to initialize product
    x0_ptrs = base_ptr + h_offsets[:, None] * W + w_offsets[None, :]
    prod_acc = tl.load(x0_ptrs, mask=mask_2d, other=0.0)

    # Multiply in remaining channels
    for c in tl.range(1, C):
        xc_ptrs = base_ptr + c * H * W + h_offsets[:, None] * W + w_offsets[None, :]
        xc = tl.load(xc_ptrs, mask=mask_2d, other=0.0)
        prod_acc = prod_acc * xc

    # Cumsum over H (axis 0)
    cumsum_acc = tl.cumsum(prod_acc, axis=0)

    # Store to OUT[b, 0, h, w]
    out_ptrs = OUT_ptr + pid_b * H * W + h_offsets[:, None] * W + w_offsets[None, :]
    tl.store(out_ptrs, cumsum_acc, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x_contig = x.contiguous()
        out = torch.empty((B, 1, H, W), dtype=x_contig.dtype, device=x_contig.device)

        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_W = triton.next_power_of_2(W)

        grid = (B,)
        _prod_cumsum_kernel[grid](
            x_contig, out,
            B, C, H, W,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
