import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(X1, X2, OUT, M, N, K):
    # Each program handles one (batch, row) of the output
    row = tl.program_id(0)
    batch = tl.program_id(1)
    # Load the row of X1: shape (K,)
    k_offs = tl.arange(0, 16)
    k_mask = k_offs < K
    x1_row = tl.load(X1 + batch * M * K + row * K + k_offs, mask=k_mask, other=0)
    # Load the full X2 matrix for this batch: shape (K, N)
    # We'll compute each output element individually
    n_offs = tl.arange(0, 16)
    n_mask = n_offs < N
    for i in range(0, N):
        col_vals = tl.load(X2 + batch * K * N + k_offs * N + i, mask=k_mask, other=0)
        result = tl.sum(x1_row * col_vals) / 2.0
        tl.store(OUT + batch * M * N + row * N + i, result)


class ModelNew(torch.nn.Module):
    def forward(self, x1, x2):
        batch, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty((batch, M, N), dtype=x1.dtype, device=x1.device)
        grid = (M, batch)
        _bmm_div_kernel[grid](x1, x2, out, M, N, K)
        return out
