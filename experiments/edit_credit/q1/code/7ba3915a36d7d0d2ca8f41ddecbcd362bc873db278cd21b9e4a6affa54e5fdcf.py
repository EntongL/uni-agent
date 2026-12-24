import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_cumsum_col_kernel(X_ptr, OUT_ptr,
                            B, C, W,
                            H: tl.constexpr,
                            C_POW2: tl.constexpr):
    # Each program handles one (b, w) column - all H elements
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    w = pid_w
    b = pid_b

    # Load all x[b, c, h, w] for c in [0,C), h in [0,H)
    # x[b, c, h, w] = X_ptr[b*C*H*W + c*H*W + h*W + w]
    c_idxs = tl.arange(0, C_POW2)
    h_idxs = tl.arange(0, H)
    c_mask = c_idxs < C

    # Load shape (C_POW2, H): x[b, c, h, w]
    offsets = b * C * H * W + w + c_idxs[:, None] * H * W + h_idxs[None, :] * W
    mask_2d = c_mask[:, None]
    x_2d = tl.load(X_ptr + offsets, mask=mask_2d, other=1.0)

    # Product over channels (axis=0): shape (H,)
    prod_h = tl.prod(x_2d, axis=0)

    # Now need inclusive cumsum over h for this 1D vector of size H
    # Since H is constexpr and small (32), we can use a trick:
    # Create a lower-triangular mask and do a reduction
    # cumsum[h] = sum_{h'=0}^{h} prod_h[h']
    # Use: cumsum = sum over h' of (h' <= h) * prod_h[h']
    # This is: for each h, sum(prod_h[h'] * (h'<=h))

    # Alternative: iterative approach won't work in Triton for dynamic loops
    # Let's use the broadcast trick but in 2D (not 3D)
    # reshape prod_h to (H, 1), create mask (H, H) where mask[i,j] = 1 if j<=i
    # then result[i] = sum_j mask[i,j] * prod_h[j]

    # Actually, let's just use tl.cumsum on the 1D vector
    cumsum_1d = tl.cumsum(prod_h, axis=0)

    # Store: out[b, 0, h, w] = OUT_ptr[b*H*W + h*W + w]
    out_offsets = b * H * W + h_idxs * W + w
    tl.store(OUT_ptr + out_offsets, cumsum_1d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        H_np = triton.next_power_of_2(H)
        C_np = triton.next_power_of_2(C)
        grid = (B, W)

        _prod_cumsum_col_kernel[grid](
            x, out,
            B, C, W,
            H=H_np,
            C_POW2=C_np,
        )
        return out
