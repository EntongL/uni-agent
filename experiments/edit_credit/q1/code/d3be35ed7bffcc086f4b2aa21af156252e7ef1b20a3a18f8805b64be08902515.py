import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _fused_sigmoid_glu_kernel(X_ptr, Out_ptr,
                              M, N,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """
    X has shape (M, 2*N) contiguous in memory.
    Operation:
      s = sigmoid(X)          # elementwise sigmoid on full X
      out = GLU(s)            # split s into two halves along last dim, out = s1 * sigmoid(s2)
    So: out[i,j] = sigmoid(X[i,j]) * sigmoid(sigmoid(X[i,j+N]))
    Out has shape (M, N).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_idx = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_idx = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_valid = m_idx < M
    n_valid = n_idx < N
    mask = m_valid[:, None] & n_valid[None, :]

    TWO_N = 2 * N
    # First half element: X[row, col]
    ptrs_a = X_ptr + m_idx[:, None] * TWO_N + n_idx[None, :]
    # Second half element: X[row, col + N]
    ptrs_b = X_ptr + m_idx[:, None] * TWO_N + (n_idx[None, :] + N)

    a_raw = tl.load(ptrs_a, mask=mask, other=0.0)
    b_raw = tl.load(ptrs_b, mask=mask, other=0.0)

    # Inline sigmoid: 1/(1+exp(-x))
    # Use tl.math.exp if available, else tl.exp
    neg_a = -a_raw
    neg_b = -b_raw

    exp_neg_a = tl.exp(neg_a)
    exp_neg_b = tl.exp(neg_b)

    sig_a = 1.0 / (1.0 + exp_neg_a)
    sig_b = 1.0 / (1.0 + exp_neg_b)

    # GLU: sig_a * sigmoid(sig_b)
    neg_sig_b = -sig_b
    exp_neg_sigb = tl.exp(neg_sig_b)
    sig_sig_b = 1.0 / (1.0 + exp_neg_sigb)

    result = sig_a * sig_sig_b

    out_ptrs = Out_ptr + m_idx[:, None] * N + n_idx[None, :]
    tl.store(out_ptrs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_contig = x.contiguous()
        input_ndim = x_contig.dim()
        last_dim_size = x_contig.shape[-1]
        half_size = last_dim_size // 2

        if input_ndim == 2:
            M_rows, K_cols = x_contig.shape
            work_2d = x_contig
        else:
            flat_rows = x_contig.numel() // last_dim_size
            work_2d = x_contig.view(flat_rows, last_dim_size)
            M_rows, K_cols = work_2d.shape

        N_half = K_cols // 2
        out_2d = torch.empty((M_rows, N_half), device=x_contig.device, dtype=x_contig.dtype)

        # Pick power-of-2 block dims that cover the problem without exceeding limits
        BM_cand = 1
        while BM_cand < M_rows and BM_cand < 128:
            BM_cand *= 2
        if BM_cand > 128:
            BM_cand = 128
        # Ensure power of 2
        BM = max(1, triton.next_power_of_2(min(M_rows, 128)))

        BN = max(1, triton.next_power_of_2(min(N_half, 128)))

        grid_m = triton.cdiv(M_rows, BM)
        grid_n = triton.cdiv(N_half, BN)

        _fused_sigmoid_glu_kernel[(grid_m, grid_n)](
            work_2d, out_2d, M_rows, N_half,
            BLOCK_M=BM, BLOCK_N=BN,
        )

        if input_ndim == 2:
            return out_2d
        else:
            target_shape = tuple(x_contig.shape[:-1]) + (half_size,)
            return out_2d.view(target_shape)
