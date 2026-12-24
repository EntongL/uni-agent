import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(x_ptr, out_ptr, N, M,
                             BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    """
    Input x shape (N, M). dim1=0, dim2=1.
    y = transpose(x, 0, 1)   -> shape (M, N)
    out = cumsum(y, dim=1)   -> shape (M, N)
    out[i, j] = sum_{k<=j} x[k, i]
    """
    pid_i = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_m * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_M)

    # mask over k (row dimension of x)
    mask_k = offs_k < M
    mask_n = offs_n < N

    running = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
    for base in range(0, M, BLOCK_M):
        cur_k = base + offs_k
        cur_mask_k = cur_k < M
        # x[cur_k, offs_n] -> (BLOCK_M, BLOCK_N)
        ptrs = x_ptr + cur_k[:, None] * N + offs_n[None, :]
        xtile = tl.load(ptrs, mask=cur_mask_k[:, None] & mask_n[None, :], other=0.0)
        colsum = tl.sum(xtile, 0)
        running += colsum
        # store this column's prefix value
        optrs = out_ptr + pid_i * N + offs_n
        tl.store(optrs, running, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        # general fallback: handle the specific (0,1) transpose-cumsum case with a kernel.
        if x.dim() == 2:
            N, M = x.shape  # N rows, M cols
            if self.dim1 == 0 and self.dim2 == 1:
                out = torch.empty((M, N), dtype=x.dtype, device=x.device)
                BLOCK_N = 64
                BLOCK_M = 64
                grid = (M, triton.cdiv(N, BLOCK_N))
                _transpose_cumsum_kernel[grid](x, out, N, M,
                                               BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
                return out
        # Generic fallback (still computes the operator; primary path is Triton above)
        x = torch.transpose(x, self.dim1, self.dim2)
        x = torch.cumsum(x, dim=self.dim2)
        return x
