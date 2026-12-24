import torch
import triton
import triton.language as tl


@triton.jit
def _topk_stack_kernel(X_ptr, OUT_ptr,
                       M, N,
                       K: tl.constexpr,
                       BLOCK_N: tl.constexpr):
    row = tl.program_id(0)

    cols = tl.arange(0, BLOCK_N)
    mask_n = cols < N
    NEG_INF = float('-inf')
    # Load row, promote to float64
    x_row = tl.load(X_ptr + row * N + cols, mask=mask_n, other=NEG_INF).to(tl.float64)

    # OUT shape: (2, M, K), contiguous
    # OUT[0, row, k] = top_values[row, k]
    # OUT[1, row, k] = top_indices[row, k]

    x_work = x_row
    col_f64 = cols.to(tl.float64)
    for k_pos in tl.static_range(K):
        cur_max_val = tl.max(x_work)
        # Find index of first occurrence of max
        is_max = (x_work == cur_max_val) & mask_n
        # At max positions, put column index; elsewhere put NEG_INF
        idx_f = tl.where(is_max, col_f64, NEG_INF)
        cur_max_idx = tl.max(idx_f)

        # Store value and index
        tl.store(OUT_ptr + row * K + k_pos, cur_max_val)
        tl.store(OUT_ptr + M * K + row * K + k_pos, cur_max_idx)

        # Mask out selected element
        x_work = tl.where(col_f64 == cur_max_idx, NEG_INF, x_work)


class ModelNew(torch.nn.Module):
    def __init__(self, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        M, N = x.shape
        K = self.k
        out_dtype = torch.promote_types(x.dtype, torch.int64)
        out = torch.empty((2, M, K), dtype=out_dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _topk_stack_kernel[(M,)](
            x, out,
            M, N,
            K=K,
            BLOCK_N=BLOCK_N,
        )
        return out
