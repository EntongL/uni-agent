import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    # Each program handles one row i.
    # mask[i,j] = (j >= i). kept in row i (i < N): cols j in [i, N-1], count = N - i.
    # rows i >= N keep 0 elements.
    i = tl.program_id(0)

    # number of kept elements in rows strictly before i
    # row r contributes max(0, N - r) for r in [0, min(M,N))
    # We only launch one program per row for i in [0, M).
    # For i, count_before = sum_{r=0}^{i-1} max(0, N - r)
    # If i >= N: count_before = sum_{r=0}^{N-1} (N - r) = N*(N+1)/2
    # If i < N: count_before = sum_{r=0}^{i-1} (N - r) = i*N - i*(i-1)/2

    if i < N:
        count_before = i * N - i * (i - 1) // 2
        num_in_row = N - i
    else:
        count_before = N * (N + 1) // 2
        num_in_row = 0

    # kept columns in row i are j = i, i+1, ..., i+num_in_row-1  (== N-1)
    # For each kept element j, its output index = count_before + (j - i)
    # Loop over kept elements in blocks.
    offs = tl.arange(0, BLOCK_SIZE)
    j_base = i  # first kept column
    # iterate in chunks of BLOCK_SIZE within num_in_row
    for start in tl.range(0, num_in_row, BLOCK_SIZE):
        jj = start + offs
        mask = jj < num_in_row
        j = j_base + jj
        vals = tl.load(x_ptr + i * N + j, mask=mask)
        out_idx = count_before + jj
        tl.store(out_ptr + out_idx, vals, mask=mask)


def _total_kept(M, N):
    n = min(M, N)
    # sum_{r=0}^{n-1} (N - r) = n*N - n*(n-1)//2
    return n * N - n * (n - 1) // 2


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        total = _total_kept(M, N)
        out = torch.empty(total, dtype=x.dtype, device=x.device)
        if total > 0:
            BLOCK_SIZE = 256
            grid = (M,)
            _triu_masked_select_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
