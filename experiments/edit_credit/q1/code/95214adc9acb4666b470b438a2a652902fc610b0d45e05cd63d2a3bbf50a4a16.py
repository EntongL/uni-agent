import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_avgpool1d_kernel(
    X_ptr, OUT_ptr,
    B, C, L,
    kernel_size, stride, padding,
    OUT_L,  # output length after pool on the C dimension
    BLOCK_L: tl.constexpr,
):
    """
    X shape: (B, C, L)
    We compute:
      xt = transpose(X, 1, 2)  -> (B, L, C)
      pooled = AvgPool1d(kernel_size, stride, padding)(xt)  -> (B, L, OUT_C)
      out = transpose(pooled, 1, 2)  -> (B, OUT_C, L)

    Each program handles one (b, out_c) pair and a block of L elements.
    out[b, oc, l] = mean over kernel window of xt[b, l, :] with padding
    xt[b, l, c] = X[b, c, l]

    For output position oc, the window in the padded C-dim starts at oc*stride - padding
    and has size kernel_size.
    padded_xt at position p = xt[b, l, p] if 0 <= p < C else 0
    window covers padded positions [oc*stride, oc*stride + kernel_size)
    which map to original c indices [oc*stride - padding, oc*stride - padding + kernel_size)
    """
    pid_bc = tl.program_id(0)  # b * OUT_C + oc
    pid_l = tl.program_id(1)   # block index along L

    b = pid_bc // OUT_L
    oc = pid_bc % OUT_L

    l_start = pid_l * BLOCK_L
    l_offsets = l_start + tl.arange(0, BLOCK_L)
    l_mask = l_offsets < L

    # For this output position oc, the kernel window in original C indices:
    # c_start = oc * stride - padding
    # c_end = c_start + kernel_size
    c_start = oc * stride - padding
    # c indices in window: c_start + i for i in [0, kernel_size)
    # valid if 0 <= c_start + i < C

    # We'll sum over the kernel_size elements
    # Since kernel_size is small (3), we unroll
    total = tl.zeros((BLOCK_L,), dtype=X_ptr.dtype.element_ty)
    for i in tl.static_range(kernel_size):
        c_idx = c_start + i
        # mask: valid l and valid c
        c_valid = (c_idx >= 0) & (c_idx < C)
        if c_valid:
            # X[b, c_idx, l] for each l in block
            x_vals = tl.load(X_ptr + b * C * L + c_idx * L + l_offsets, mask=l_mask, other=0.0)
            total += x_vals
        # else: padding, contributes 0

    avg = total / kernel_size.to(X_ptr.dtype.element_ty)

    # Store to OUT[b, oc, l]
    out_offsets = b * OUT_L * L + oc * L + l_offsets
    tl.store(OUT_ptr + out_offsets, avg, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        # Output "length" after pooling on the C dimension (which becomes the spatial dim after transpose)
        # After transpose, spatial dim = in_channels, channels = L
        # Padded spatial = in_channels + 2*padding
        # OUT_C = (in_channels + 2*padding - kernel_size) // stride + 1
        self.out_c = (in_channels + 2 * padding - kernel_size) // stride + 1

    def forward(self, x):
        B, C, L = x.shape
        OUT_C = self.out_c
        out = torch.empty((B, OUT_C, L), device=x.device, dtype=x.dtype)

        BLOCK_L = triton.next_power_of_2(L)
        # Grid: (B * OUT_C, ceil(L / BLOCK_L))
        grid = (B * OUT_C, triton.cdiv(L, BLOCK_L))
        _transpose_avgpool1d_kernel[grid](
            x, out,
            B, C, L,
            self.kernel_size, self.stride, self.padding,
            OUT_C,
            BLOCK_L=BLOCK_L,
        )
        return out
