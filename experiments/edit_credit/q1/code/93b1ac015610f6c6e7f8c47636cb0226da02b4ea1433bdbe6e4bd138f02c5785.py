import torch
import triton
import triton.language as tl


@triton.jit
def _mul_repeat_interleave_kernel(
    X, OUT,
    M, N, K,          # input dims: M, N, K
    R,                # repeat_times
    multiplier,
    NR,               # N * R output dim1 size
    BLOCK_I: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program handles one output row-block (over dim1) for a fixed m, k-tile.
    # We flatten (m, n_out) into a single linear index space to keep grid simple.
    pid_i = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    # pid_i indexes over M * NR output rows flattened. Recover m and n_out.
    # row_flat in [0, M*NR). m = row_flat // NR, n_out = row_flat % NR.
    # We process BLOCK_I consecutive flattened rows at a time.
    row_base = pid_i * BLOCK_I
    ar_i = tl.arange(0, BLOCK_I)
    row_flat = row_base + ar_i

    m_idx = row_flat // NR
    n_out = row_flat - m_idx * NR
    src_n = n_out // R

    mask_k = offs_k < K
    # all rows valid since grid covers exactly M*NR rows
    mask = mask_k[None, :]

    # X is (M, N, K); element (m, src_n, k)
    x_ptrs = X + (m_idx * N + src_n) * K + offs_k[None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0)
    x = x * multiplier

    # OUT is (M, NR, K); element (m, n_out, k)
    out_ptrs = OUT + (m_idx * NR + n_out) * K + offs_k[None, :]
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
        out_shape = list(x.shape)
        out_shape[self.input_size] = NR
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        # Choose block sizes as powers of two covering K and a row-block.
        BLOCK_K = 1
        kk = K
        while BLOCK_K < kk:
            BLOCK_K = BLOCK_K * 2
        if BLOCK_K < 16:
            BLOCK_K = 16

        # rows per program: keep small; total rows = M*NR
        total_rows = M * NR
        BLOCK_I = 1
        # aim for a moderate number of row programs
        target_row_progs = 256
        while (total_rows // BLOCK_I) > target_row_progs and BLOCK_I < 1024:
            BLOCK_I = BLOCK_I * 2

        grid_i = (total_rows + BLOCK_I - 1) // BLOCK_I
        grid_k = (K + BLOCK_K - 1) // BLOCK_K
        grid = (grid_i, grid_k)
        _mul_repeat_interleave_kernel[grid](
            x, out,
            M, N, K,
            R,
            self.multiplier,
            NR,
            BLOCK_I=BLOCK_I,
            BLOCK_K=BLOCK_K,
        )
        return out
