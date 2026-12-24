import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(x_ptr, out_ptr, N, M,
                             BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    """
    x shape (N, M). dim1=0, dim2=1.
    y = transpose(x, 0, 1) -> shape (M, N); y[i, t] = x[t, i]
    out = cumsum(y, dim=1) -> shape (M, N)
    out[i, j] = sum_{t<=j} x[t, i]
    Grid: (M,). Each program handles one output row i and loops over j (the N axis),
    accumulating a prefix over t (<= j) of x[t, i].
    """
    i = tl.program_id(0)  # fixed second-dim index of x, in [0, M)

    offs_t = tl.arange(0, BLOCK_N)  # t axis (first dim of x), up to j
    # We compute out[i, j] for all j by a running scan along j.
    # out[i, j] = sum_{t<=j} x[t, i]. This is a 1D inclusive scan over j where the
    # integrand at position j is x[j, i]. So load column x[:, i] (length N) and scan.

    # Process j in blocks; maintain running total.
    running = 0.0
    # x[j, i] for j in [0, N): stride over j is N (row-major, x shape (N,M) -> x[j,i] at j*M + i)
    # Wait: x shape (N, M), x[j, i] with j in [0,N), i in [0,M). Row stride = M.
    for jb in range(0, N, BLOCK_N):
        cur_j = jb + offs_t
        mask_j = cur_j < N
        ptrs = x_ptr + cur_j * M + i
        col = tl.load(ptrs, mask=mask_j, other=0.0)
        # inclusive scan within block
        cscan = tl.cumsum(col, 0)
        block_out = cscan + running
        optrs = out_ptr + i * N + cur_j
        tl.store(optrs, block_out, mask=mask_j)
        # update running with block total
        running += tl.sum(col, 0)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 2 and self.dim1 == 0 and self.dim2 == 1:
            N, M = x.shape  # x shape (N, M)
            out = torch.empty((M, N), dtype=x.dtype, device=x.device)
            BLOCK_N = 128
            grid = (M,)
            _transpose_cumsum_kernel[grid](x, out, N, M,
                                           BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_N)
            return out
        x = torch.transpose(x, self.dim1, self.dim2)
        x = torch.cumsum(x, dim=self.dim2)
        return x
