import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixelshuffle_mean_kernel(
    X_ptr, OUT_ptr,
    B, C, H_in, W_in, r,
    H_out, W_out,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    # Output spatial tile offsets
    h_out_offsets = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w_out_offsets = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # Map output coords to input coords
    h_in_idx = h_out_offsets // r  # shape [BLOCK_H]
    i_idx = h_out_offsets % r      # shape [BLOCK_H]
    w_in_idx = w_out_offsets // r  # shape [BLOCK_W]
    j_idx = w_out_offsets % r      # shape [BLOCK_W]

    # For each c in [0, C), the input channel is c * r^2 + i * r + j
    # We'll loop over c in blocks of BLOCK_C
    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=X_ptr.dtype.element_ty)

    r2 = r * r
    for c_start in range(0, C, BLOCK_C):
        c_offsets = c_start + tl.arange(0, BLOCK_C)  # [BLOCK_C]
        # channel_idx[c, i, j] = c * r2 + i * r + j
        # Shape: [BLOCK_C, BLOCK_H, BLOCK_W]
        ch_idx = c_offsets[:, None, None] * r2 + i_idx[None, :, None] * r + j_idx[None, None, :]
        # input[b, ch, h_in, w_in]
        # We need: X[b, ch_idx[c,i,j], h_in_idx[i], w_in_idx[j]]
        # Load shape: [BLOCK_C, BLOCK_H, BLOCK_W]
        x_ptrs = X_ptr + pid_b * (C * r2 * H_in * W_in) \
            + ch_idx[:, :, :, None] * (H_in * W_in) \
            + h_in_idx[None, :, None] * W_in \
            + w_in_idx[None, None, :]

        # Actually let me reconsider the indexing.
        # X is [B, C*r2, H_in, W_in] contiguous
        # X[b, ch, h, w] is at offset: b * (C*r2*H_in*W_in) + ch * (H_in*W_in) + h * W_in + w

        # For output pixel (h_out, w_out) where h_out = h_in*r + i, w_out = w_in*r + j:
        # input channel = c * r2 + i * r + j
        # input spatial = (h_in, w_in)

        # Let me reshape: for fixed (i, j) from (h_out, w_out), we sum over c
        # x_val[c, i_pos, j_pos] = X[b, c*r2 + i*r + j, h_in[i_pos], w_in[j_pos]]

        # h_in_idx has shape [BLOCK_H], w_in_idx has shape [BLOCK_W]
        # i_idx has shape [BLOCK_H], j_idx has shape [BLOCK_W]
        # ch_idx[c, i_pos, j_pos] = c*r2 + i_idx[i_pos]*r + j_idx[j_pos]  -- shape [BLOCK_C, BLOCK_H, BLOCK_W]

        # Pointer: X + b*stride_b + ch*stride_ch + h_in*stride_h + w_in
        # stride_b = C*r2*H_in*W_in, stride_ch = H_in*W_in, stride_h = W_in, stride_w = 1

        load_mask = (c_offsets[:, None, None] < C)  # [BLOCK_C, 1, 1]
        # Also need spatial masks
        h_mask = (h_out_offsets < H_out)[None, :, None]  # [1, BLOCK_H, 1]
        w_mask = (w_out_offsets < W_out)[None, None, :]   # [1, 1, BLOCK_W]
        mask3d = load_mask & h_mask & w_mask

        # x_ptrs: [BLOCK_C, BLOCK_H, BLOCK_W]
        # X[b, ch, h_in, w_in] where ch = ch_idx, h_in = h_in_idx[i], w_in = w_in_idx[j]
        # But h_in_idx depends on i (which is per h_out position), and w_in_idx depends on j (per w_out position)
        # So: X_ptr + b_base + ch_idx[:,:,i,j] * (H_in*W_in) + h_in_idx[i] * W_in + w_in_idx[j]

        # Let me build this more carefully with broadcasting:
        # ch_idx shape: [BLOCK_C, BLOCK_H, BLOCK_W]
        # h_in_idx shape: [BLOCK_H] -> [1, BLOCK_H, 1]
        # w_in_idx shape: [BLOCK_W] -> [1, 1, BLOCK_W]

        h_in_b = h_in_idx[None, :, None]  # [1, BLOCK_H, 1]
        w_in_b = w_in_idx[None, None, :]  # [1, 1, BLOCK_W]

        x_ptrs = X_ptr + pid_b * (C * r2 * H_in * W_in) \
            + ch_idx * (H_in * W_in) \
            + h_in_b * W_in \
            + w_in_b

        vals = tl.load(x_ptrs, mask=mask3d, other=0.0)  # [BLOCK_C, BLOCK_H, BLOCK_W]
        # Sum over c axis
        acc += tl.sum(vals, axis=0)  # [BLOCK_H, BLOCK_W]

    acc = acc / C.to(acc.dtype)

    # Store to OUT[b, 0, h_out, w_out]
    # OUT shape: [B, 1, H_out, W_out]
    out_ptrs = OUT_ptr + pid_b * (H_out * W_out) + h_out_offsets[:, None] * W_out + w_out_offsets[None, :]
    out_mask = (h_out_offsets[:, None] < H_out) & (w_out_offsets[None, :] < W_out)
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x):
        B, C_r2, H_in, W_in = x.shape
        r = self.r
        C = C_r2 // (r * r)
        H_out = H_in * r
        W_out = W_in * r

        out = torch.empty((B, 1, H_out, W_out), device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        BLOCK_W = 8
        BLOCK_C = 4

        grid = (B, triton.cdiv(H_out, BLOCK_H), triton.cdiv(W_out, BLOCK_W))
        _pixelshuffle_mean_kernel[grid](
            x, out,
            B, C, H_in, W_in, r,
            H_out, W_out,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
            BLOCK_C=BLOCK_C,
        )
        return out
