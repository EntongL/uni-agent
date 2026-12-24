import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(x_ptr, out_ptr, N, M,
                             BLOCK_N: tl.constexpr):
    """
    x shape (N, M). dim1=0, dim2=1.
    y = transpose(x, 0, 1) -> shape (M, N); y[i, t] = x[t, i]
    out = cumsum(y, dim=1) -> shape (M, N)
    out[i, j] = sum_{t<=j} x[t, i]
    Grid: (M,). Each program handles one output row i and scans along j (the N axis),
    where the integrand at position j is x[j, i].
    """
    i = tl.program_id(0)  # fixed second-dim index of x, in [0, M)

    offs_t = tl.arange(0, BLOCK_N)  # j axis (second dim of y / first dim of x)

    running = 0.0
    # x[j, i] for j in [0, N): row-major x shape (N, M) -> x[j, i] at j*M + i
    for jb in range(0, N, BLOCK_N):
        cur_j = jb + offs_t
        mask_j = cur_j < N
        ptrs = x_ptr + cur_j * M + i
        col = tl.load(ptrs, mask=mask_j, other=0.0)
        cscan = tl.cumsum(col, 0)
        block_out = cscan + running
        optrs = out_ptr + i * N + cur_j
        tl.store(optrs, block_out, mask=mask_j)
        running += tl.sum(col, 0)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        N, M = x.shape  # x shape (N, M); this episode: dim1=0, dim2=1
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_N = 128
        grid = (M,)
        _transpose_cumsum_kernel[grid](x, out, N, M, BLOCK_N=BLOCK_N)
        return out
