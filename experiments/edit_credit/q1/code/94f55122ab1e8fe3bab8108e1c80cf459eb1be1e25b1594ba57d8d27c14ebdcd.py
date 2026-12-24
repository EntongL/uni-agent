import torch
import triton
import triton.language as tl


@triton.jit
def _stack_ceil_kernel(X_ptr, Y_ptr, OUT_ptr,
                       M, N,  # M = batch size of each input (32), N = remaining elements (3*256*256)
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    m_offsets = m_start + tl.arange(0, BLOCK_M)
    n_offsets = n_start + tl.arange(0, BLOCK_N)

    m_mask = m_offsets < M
    n_mask = n_offsets < N
    mask2d = m_mask[:, None] & n_mask[None, :]

    # Load x tile and compute ceil
    x_ptrs = X_ptr + m_offsets[:, None] * N + n_offsets[None, :]
    x_vals = tl.load(x_ptrs, mask=mask2d, other=0.0)
    x_ceil = tl.ceil(x_vals)

    # Store x_ceil to OUT[0:M, :]
    out_x_ptrs = OUT_ptr + m_offsets[:, None] * N + n_offsets[None, :]
    tl.store(out_x_ptrs, x_ceil, mask=mask2d)

    # Load y tile and compute ceil
    y_ptrs = Y_ptr + m_offsets[:, None] * N + n_offsets[None, :]
    y_vals = tl.load(y_ptrs, mask=mask2d, other=0.0)
    y_ceil = tl.ceil(y_vals)

    # Store y_ceil to OUT[M:2*M, :]
    out_y_ptrs = OUT_ptr + (M + m_offsets[:, None]) * N + n_offsets[None, :]
    tl.store(out_y_ptrs, y_ceil, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        # x, y shape: (32, 3, 256, 256), dim=0
        # stack along dim=0 -> (64, 3, 256, 256), then ceil
        orig_shape = x.shape
        M = orig_shape[0]  # 32
        N = 1
        for s in orig_shape[1:]:
            N *= s

        x_2d = x.contiguous().view(M, N)
        y_2d = y.contiguous().view(M, N)
        out = torch.empty((2 * M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 256

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _stack_ceil_kernel[grid](x_2d, y_2d, out, M, N,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        # Reshape to (2*M, 3, 256, 256)
        out_shape = list(orig_shape)
        out_shape[self.dim] = 2 * orig_shape[self.dim]
        return out.view(out_shape)
