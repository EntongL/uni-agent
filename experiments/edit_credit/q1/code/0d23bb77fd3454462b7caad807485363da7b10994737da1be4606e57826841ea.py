import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_cumsum_kernel(X_ptr, OUT_ptr,
                        M, C, H, W,
                        BLOCK_H: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_w = tl.program_id(1)

    h_offsets = tl.arange(0, BLOCK_H)
    mask_h = h_offsets < H

    # X[m, c, h, w] flat offset: m*(C*H*W) + c*(H*W) + h*W + w
    # For fixed m, w: base_c = X_ptr + (pid_m*C + c)*H*W + pid_w
    # Load each channel as a vector of shape (BLOCK_H,) and multiply

    # Initialize product with ones
    prod_vals = tl.ones([BLOCK_H], dtype=X_ptr.dtype.element_ty)

    for c in tl.range(0, C):
        ptrs = X_ptr + (pid_m * C + c) * H * W + h_offsets * W + pid_w
        vals = tl.load(ptrs, mask=mask_h, other=1.0)
        prod_vals = prod_vals * vals

    # Inclusive cumsum over height
    cumsum_vals = tl.cumsum(prod_vals, axis=0)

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

        _prod_cumsum_kernel[(M, W)](
            x, out,
            M, C, H, W,
            BLOCK_H=BLOCK_H,
        )
        return out
