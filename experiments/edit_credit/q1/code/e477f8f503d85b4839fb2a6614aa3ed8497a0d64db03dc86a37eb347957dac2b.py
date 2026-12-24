import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_cumsum_kernel(X_ptr, OUT_ptr,
                        B, C, W,
                        H: tl.constexpr,
                        BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    w_offsets = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    h_all = tl.arange(0, H)

    # Step 1: Compute product over channels for all (h, w) positions
    # X shape: (B, C, H, W), element at x[b,c,h,w] = X_ptr[b*C*H*W + c*H*W + h*W + w]
    prod_acc = tl.zeros((H, BLOCK_W), dtype=X_ptr.dtype.element_ty)
    for c in tl.range(0, C):
        x_tile = tl.load(X_ptr + (pid_b * C + c) * H * W + h_all[:, None] * W + w_offsets[None, :])
        if c == 0:
            prod_acc = x_tile
        else:
            prod_acc = prod_acc * x_tile
    # prod_acc[h_idx, w_idx] = prod_c x[b, c, h_start+h_idx, w_start+w_idx]

    # Step 2: Inclusive cumsum over h (axis 0)
    # Manual inclusive cumsum: out[h] = sum_{h'=0}^{h} prod_acc[h']
    # Use tl.cumsum which is inclusive
    cumsum_result = tl.cumsum(prod_acc, axis=0)

    # Store to OUT: shape (B, 1, H, W), element at out[b,0,h,w] = OUT_ptr[b*H*W + h*W + w]
    out_ptrs = OUT_ptr + pid_b * H * W + h_all[:, None] * W + w_offsets[None, :]
    tl.store(out_ptrs, cumsum_result)


@triton.jit
def _prod_cumsum_kernel_manual(X_ptr, OUT_ptr,
                               B, C, W,
                               H: tl.constexpr,
                               BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    w_offsets = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    h_all = tl.arange(0, H)

    # Step 1: Compute product over channels
    prod_acc = tl.zeros((H, BLOCK_W), dtype=X_ptr.dtype.element_ty)
    for c in tl.range(0, C):
        x_tile = tl.load(X_ptr + (pid_b * C + c) * H * W + h_all[:, None] * W + w_offsets[None, :])
        if c == 0:
            prod_acc = x_tile
        else:
            prod_acc = prod_acc * x_tile

    # Step 2: Manual inclusive cumsum over h using a running sum approach
    # For each h position, sum all prod_acc[0:h+1, :]
    # We'll iterate h from 0 to H-1 and accumulate
    # But we need to store results for all h positions...
    # Alternative: use the fact that cumsum[h] = cumsum[h-1] + prod_acc[h]
    # We can do this with a scan operation

    # Let's try: reshape to 1D, do cumsum, reshape back
    # Actually, let's just use a different formulation:
    # Create a mask matrix where mask[i,j] = 1 if j <= i, then do matmul-like sum
    # cumsum_result[i, w] = sum_j (mask[i,j] * prod_acc[j, w])

    h_rows = tl.arange(0, H)
    # mask[i,j] = 1 if j <= i
    mask = (h_all[None, :] <= h_all[:, None]).to(prod_acc.dtype)
    # cumsum_result[i,w] = sum_j mask[i,j] * prod_acc[j,w]
    # This is a matrix multiplication: mask @ prod_acc
    cumsum_result = tl.sum(mask[:, :, None] * prod_acc[None, :, :], axis=1)

    out_ptrs = OUT_ptr + pid_b * H * W + h_all[:, None] * W + w_offsets[None, :]
    tl.store(out_ptrs, cumsum_result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        H_np = triton.next_power_of_2(H)
        BLOCK_W = min(triton.next_power_of_2(W), 32)
        grid = (B, triton.cdiv(W, BLOCK_W))

        _prod_cumsum_kernel_manual[grid](
            x, out,
            B, C, W,
            H=H_np,
            BLOCK_W=BLOCK_W,
        )
        return out
