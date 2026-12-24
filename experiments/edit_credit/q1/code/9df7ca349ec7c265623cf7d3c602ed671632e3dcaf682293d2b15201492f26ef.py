import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_cumsum_kernel(X_ptr, OUT_ptr,
                        M, C, H, W,
                        BLOCK_H: tl.constexpr,
                        BLOCK_C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_w = tl.program_id(1)

    h_offsets = tl.arange(0, BLOCK_H)
    c_offsets = tl.arange(0, BLOCK_C)
    mask_h = h_offsets < H
    mask_c = c_offsets < C
    mask_2d = mask_h[:, None] & mask_c[None, :]

    # X[m, c, h, w] flat offset: m*(C*H*W) + c*(H*W) + h*W + w
    # For fixed m, w: base + c*(H*W) + h*W
    base = X_ptr + pid_m * C * H * W + pid_w
    # tile shape: (BLOCK_H, BLOCK_C), tile[h, c] = X[m, c, h, w]
    tile = tl.load(base + c_offsets[None, :] * (H * W) + h_offsets[:, None] * W,
                   mask=mask_2d, other=0.0)

    # Product over channels (axis=1)
    prod_vals = tl.prod(tile, axis=1)  # shape: (BLOCK_H,)

    # Inclusive cumsum over height
    cumsum_vals = tl.cumsum(prod_vals, axis=0)  # shape: (BLOCK_H,)

    # Store to OUT[m, 0, h, w], OUT shape: (M, 1, H, W)
    out_ptr = OUT_ptr + pid_m * H * W + pid_w
    tl.store(out_ptr + h_offsets * W, cumsum_vals, mask=mask_h)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((M, 1, H, W), dtype=x.dtype, device=x.device)

        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_C = triton.next_power_of_2(C)

        _prod_cumsum_kernel[(M, W)](
            x, out,
            M, C, H, W,
            BLOCK_H=BLOCK_H,
            BLOCK_C=BLOCK_C,
        )
        return out
