import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _sigmoid_fwd(x):
    # sigmoid via exp to avoid reliance on tl.sigmoid availability
    return 1.0 / (1.0 + tl.exp(-x))


@triton.jit
def _glu_after_sigmoid_kernel(X_ptr, Out_ptr,
                              M, N,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """
    X has shape (M, 2*N) contiguous.
    Computes: out[i,j] = sigmoid(X[i,j]) * sigmoid(sigmoid(X[i, j+N]))
    Out has shape (M, N).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    m_offsets = m_start + tl.arange(0, BLOCK_M)
    n_offsets = n_start + tl.arange(0, BLOCK_N)

    m_mask = m_offsets < M
    n_mask = n_offsets < N
    mask2d = m_mask[:, None] & n_mask[None, :]

    # Row stride is 2*N
    row_stride = 2 * N

    # Pointers for first half: X[i, j]
    x1_ptrs = X_ptr + m_offsets[:, None] * row_stride + n_offsets[None, :]
    # Pointers for second half: X[i, j + N]
    x2_ptrs = X_ptr + m_offsets[:, None] * row_stride + (n_offsets[None, :] + N)

    x1 = tl.load(x1_ptrs, mask=mask2d, other=0.0)
    x2 = tl.load(x2_ptrs, mask=mask2d, other=0.0)

    # Step 1: sigmoid of original x
    s1 = _sigmoid_fwd(x1)
    s2 = _sigmoid_fwd(x2)

    # Step 2: GLU: s1 * sigmoid(s2)
    out = s1 * _sigmoid_fwd(s2)

    out_ptrs = Out_ptr + m_offsets[:, None] * N + n_offsets[None, :]
    tl.store(out_ptrs, out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        # Flatten to 2D: (batch, feature) where feature is last dim
        last_dim = orig_shape[-1]
        half_last = last_dim // 2

        if x.dim() == 2:
            M, K = x.shape
            x_2d = x.contiguous()
        else:
            # Reshape to (prod(all but last), last_dim)
            x_2d = x.contiguous().reshape(-1, last_dim)
            M, K = x_2d.shape

        N = K // 2  # half the last dimension

        out_2d = torch.empty((M, N), device=x.device, dtype=x.dtype)

        # Choose block sizes
        BLOCK_M = min(triton.next_power_of_2(M), 64)
        BLOCK_N = min(triton.next_power_of_2(N), 128)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _glu_after_sigmoid_kernel[grid](x_2d, out_2d, M, N,
                                        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        # Reshape back to original output shape
        if x.dim() == 2:
            return out_2d
        else:
            # Output shape: orig_shape[:-1] + (half_last,)
            out_shape = orig_shape[:-1] + (half_last,)
            return out_2d.reshape(out_shape)
