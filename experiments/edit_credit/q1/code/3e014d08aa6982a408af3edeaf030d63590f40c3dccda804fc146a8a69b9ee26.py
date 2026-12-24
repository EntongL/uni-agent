import torch
import triton
import triton.language as tl


@triton.jit
def _mri_kernel(
    X, OUT,
    M, N, K,
    R,
    multiplier,
    NR,
    TOTAL_ROWS,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_k = tl.program_id(1)

    ar_r = tl.arange(0, BLOCK_R)
    ar_k = tl.arange(0, BLOCK_K)
    row_flat = pid_r * BLOCK_R + ar_r
    offs_k = pid_k * BLOCK_K + ar_k

    m_idx = row_flat // NR
    n_out = row_flat - m_idx * NR
    src_n = n_out // R

    row_valid = row_flat < TOTAL_ROWS
    k_valid = offs_k < K
    mask = row_valid[:, None] & k_valid[None, :]

    x_row = (m_idx * N + src_n) * K
    x_ptrs = X + x_row[:, None] + offs_k[None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0)
    x = x * multiplier

    out_row = (m_idx * NR + n_out) * K
    out_ptrs = OUT + out_row[:, None] + offs_k[None, :]
    tl.store(out_ptrs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_times, multiplier):
        super().__init__()
        self.input_size = input_size
        self.repeat_times = repeat_times
        self.multiplier = multiplier

    def forward(self, x):
        M, N, K = x.shape
        R = self.repeat_times
        NR = N * R
        TOTAL_ROWS = M * NR
        out_shape = list(x.shape)
        out_shape[self.input_size] = NR
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        BLOCK_K = triton.next_power_of_2(K)
        BLOCK_R = 16

        grid_r = (TOTAL_ROWS + BLOCK_R - 1) // BLOCK_R
        grid_k = (K + BLOCK_K - 1) // BLOCK_K
        grid = (grid_r, grid_k)
        _mri_kernel[grid](
            x, out,
            M, N, K,
            R,
            self.multiplier,
            NR,
            TOTAL_ROWS,
            BLOCK_R=BLOCK_R,
            BLOCK_K=BLOCK_K,
        )
        return out
