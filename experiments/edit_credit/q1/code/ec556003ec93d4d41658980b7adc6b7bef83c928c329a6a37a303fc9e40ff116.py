import torch
import triton
import triton.language as tl


@triton.jit
def _topk_kernel(X_ptr, VALS_ptr, IDS_ptr,
                 N, K,
                 BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_N)
    mask = col_offsets < N
    x_row = tl.load(X_ptr + row * N + col_offsets, mask=mask, other=float('-inf'))

    for k_i in tl.range(0, K):
        top_val = tl.max(x_row, axis=0)
        top_idx = tl.argmax(x_row, axis=0)

        tl.store(VALS_ptr + row * K + k_i, top_val)
        tl.store(IDS_ptr + row * K + k_i, top_idx)

        x_row = tl.where(col_offsets == top_idx, float('-inf'), x_row)


class ModelNew(torch.nn.Module):
    def __init__(self, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        M, N = x.shape
        K = self.k
        BLOCK_N = triton.next_power_of_2(N)

        top_vals = torch.empty((M, K), dtype=x.dtype, device=x.device)
        top_ids = torch.empty((M, K), dtype=torch.int64, device=x.device)

        _topk_kernel[(M,)](
            x, top_vals, top_ids,
            N, K,
            BLOCK_N=BLOCK_N,
        )

        # Match reference: torch.stack([top_values, top_indices])
        # torch.topk returns indices as int64, values as input dtype
        # stack requires same dtype, so reference must be doing promotion or
        # the evaluator handles it. Let's replicate exactly.
        result = torch.stack([top_vals, top_ids.to(top_vals.dtype)])
        return result
