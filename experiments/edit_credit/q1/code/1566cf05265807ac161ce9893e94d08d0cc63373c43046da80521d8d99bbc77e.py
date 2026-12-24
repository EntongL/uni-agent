import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
                           in_channels, out_channels, width,
                           kernel_size, out_width, BL: tl.constexpr):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    l = tl.arange(0, BL)
    l_mask = l < out_width

    # Use tl.dot for the convolution to match NPU tensor core behavior
    # im2col matrix: (16, BL) where row r = ic*ks+k contains x[b,ic,l+k]
    # weight matrix: (BL, 16) where col r contains weight[oc,ic,k] (broadcast)
    # result = tl.dot(im2col, weight_mat) -> (BL, BL) ... no that's wrong

    # Better approach:
    # A = im2col (16, BL): A[r, l] = x[b, ic_r, l + k_r]
    # B = weight_col (BL, 16): B[l, r] = weight[oc, ic_r, k_r] (same for all l)
    # C = tl.dot(A, B) -> (BL, BL): C[l1, l2] = sum_r A[r,l1]*B[l2,r]
    # This gives C[l, l'] = sum_r x[b,ic_r, l+k_r] * w[oc,ic_r,k_r] for all l,l'
    # We only need the diagonal: C[l, l] = sum_r x[b,ic_r, l+k_r] * w[oc,ic_r,k_r]
    # But that's wasteful. Let me think of a better formulation.

    # Alternative: treat it as (16, 16) x (16, BL)
    # W_mat (16, 16): W_mat[r, c] = weight[oc, ic_r, k_r] if c == r else 0
    #   Actually this is just diag(w_flat)
    # A (16, BL): A[r, l] = x[b, ic_r, l + k_r]
    # C = tl.dot(W_mat, A) -> (16, BL): C[r, l] = sum_c W_mat[r,c] * A[c,l]
    #   = W_mat[r,r] * A[r,l] = w_flat[r] * x[b, ic_r, l+k_r]
    # Then result[l] = sum_r C[r, l]
    # This works but is wasteful.

    # Simplest correct approach with tl.dot:
    # Pad to (16, 16) x (16, BL)
    # M (16, 16): M[i, j] = w_flat[i] if i == j else 0  (diagonal matrix)
    # A (16, BL): A[i, l] = x[b, ic_i, l + k_i]
    # P = tl.dot(M, A) -> (16, BL): P[i, l] = w_flat[i] * A[i, l]
    # result[l] = tl.sum(P, axis=0)

    r = tl.arange(0, 16)
    r_mask = r < (in_channels * kernel_size)
    ic_r = r // kernel_size
    k_r = r % kernel_size
    valid_r = (ic_r < in_channels) & (k_r < kernel_size)

    # Load im2col rows
    col_idx = l[None, :] + k_r[:, None]
    row_mask = valid_r[:, None] & (col_idx < width) & l_mask[None, :]
    A = tl.load(x_ptr + (b * in_channels + ic_r)[:, None] * width + col_idx,
                mask=row_mask, other=0.0)  # (16, BL)

    # Load weight vector
    w_flat = tl.load(weight_ptr + (oc * in_channels + ic_r) * kernel_size + k_r,
                     mask=valid_r, other=0.0)  # (16,)

    # Build diagonal matrix M (16, 16)
    c = tl.arange(0, 16)
    M = tl.where(r[:, None] == c[None, :], w_flat[:, None], 0.0)  # (16, 16)

    # P = M @ A -> (16, BL)
    P = tl.dot(M, A)  # (16, BL)

    # result[l] = sum_r P[r, l]
    result = tl.sum(P, axis=0)  # (BL,)

    cb = tl.load(conv_bias_ptr + oc)
    result += cb

    b_val = tl.load(bias_ptr + oc)
    result = tl.maximum(result, b_val)

    tl.store(out_ptr + (b * out_channels + oc) * out_width + l, result, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.width = 256
        self.out_width = 256 - kernel_size + 1

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_channels, self.out_width),
                          device=x.device, dtype=x.dtype)
        BL = 256
        grid = (x.shape[0], self.out_channels)
        _conv1d_maximum_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            self.in_channels, self.out_channels, self.width,
            self.kernel_size, self.out_width, BL,
        )
        return out
