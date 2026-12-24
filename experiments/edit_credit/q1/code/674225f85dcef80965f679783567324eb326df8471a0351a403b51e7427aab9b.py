import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X_ptr, OUT_ptr,
                            M, N,
                            BLOCK_N: tl.constexpr):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x_ptrs = X_ptr + row_idx * N + cols
    x = tl.load(x_ptrs, mask=mask, other=float('-inf'))

    # softmax along dim=1
    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    x_exp = tl.exp(x_shifted)
    x_sum = tl.sum(x_exp, axis=0)
    softmax_out = x_exp / x_sum

    # sigmoid elementwise
    sigmoid_out = 1.0 / (1.0 + tl.exp(-softmax_out))

    out_ptrs = OUT_ptr + row_idx * N + cols
    tl.store(out_ptrs, sigmoid_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_shape = x.shape
        # Handle arbitrary leading dims by flattening to 2D: (M, N) where N is last dim
        # But reference does softmax on dim=1, so we need to be careful
        # For the given shape (1, 10), dim=1 is the last dim
        # General approach: reshape so that dim=1 becomes the reduction dim
        # x shape: (d0, d1, d2, ...). softmax on dim=1.
        # Reshape to (-1, d1) won't work directly since dim=1 is not necessarily last.
        # For simplicity and correctness with the reference shape (batch, features):
        # If x is 2D: (M, N), softmax on dim=1 means reduce over N for each row.

        if x.dim() == 2:
            M, N = x.shape
        else:
            # For higher dims, reshape to put dim=1 as the last dimension
            # x.shape = (s0, s1, s2, ..., sk)
            # We want to reduce over s1. Reshape to (s0, s1, -1) -> (s0*s1_rev, s1)
            # Actually, let's just handle the general case by permuting
            # Move dim 1 to last, flatten rest
            x_perm = x.movedim(1, -1)  # (s0, s2, ..., sk, s1)
            orig_shape = x_perm.shape
            N = x_perm.shape[-1]
            x_2d = x_perm.reshape(-1, N)
            M = x_2d.shape[0]

        x_contig = x_2d.contiguous() if x.dim() != 2 else x.contiguous()
        out = torch.empty_like(x_contig)

        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _softmax_sigmoid_kernel[grid](x_contig, out, M, N, BLOCK_N=BLOCK_N)

        if x.dim() == 2:
            return out
        else:
            # Reshape back
            out_perm = out.reshape(orig_shape)
            # Move dim back: originally we moved dim 1 to last, now move last back to 1
            result = out_perm.movedim(-1, 1)
            return result
