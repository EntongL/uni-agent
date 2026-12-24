import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_softplus_kernel(
    X_ptr, IDX_ptr, OUT_ptr,
    M, N_idx, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Load indices for this block of columns
    idx = tl.load(IDX_ptr + rn)

    # Compute source pointers: X[rm, idx[rn]]
    # X is (M, K), we want X[rm[:, None], idx[None, :]]
    x_ptrs = X_ptr + rm[:, None] * K + idx[None, :]
    mask_m = rm < M
    mask_n = rn < N_idx
    mask = mask_m[:, None] & mask_n[None, :]

    x_vals = tl.load(x_ptrs, mask=mask)

    # softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x_vals))

    out_ptrs = OUT_ptr + rm[:, None] * N_idx + rn[None, :]
    tl.store(out_ptrs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_size):
        super().__init__()
        self.index_size = index_size

    def forward(self, x, index):
        M, K = x.shape
        N_idx = index.shape[0]
        out = torch.empty((M, N_idx), dtype=x.dtype, device=x.device)

        BLOCK_M = 64
        BLOCK_N = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N_idx, BLOCK_N))
        _index_select_softplus_kernel[grid](
            x, index, out,
            M, N_idx, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
