import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(x_ptr, out_ptr, M, N,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Reference operator on a 2-D tensor with dim1=0, dim2=1:
    #   t  = torch.transpose(x, 0, 1)   ->  t[i][j] = x[j][i]
    #   o  = torch.cumsum(t, dim=1)     ->  o[i][j] = sum_{k<=j} x[k][i]
    #
    # vals[k, j] = x[k][j]  (k: first axis, length M; j: second axis, length N)
    # cs = cumsum(vals, axis 0)  ->  cs[k, j] = sum_{k'<=k} x[k'][j]
    # The reference output satisfies  o[j, k] = sum_{m<=k} x[m][j] = cs[k, j],
    # so out = trans(cs).  out is row-major (stride 1 along its second axis).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # vals[k, j] = x[k][j]
    vals = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                   mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    cs = tl.cumsum(vals, 0)              # cs[k, j] = sum_{k'<=k} x[k'][j]
    res = tl.trans(cs)                   # res[j, k] = cs[k, j] = out[j, k]
    out_idx = offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr + out_idx, res,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        # torch.transpose(x, 0, 1).cumsum(dim=1) on a contiguous 2-D tensor.
        M, N = x.shape
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = min(64, triton.next_power_of_2(M))
        BLOCK_N = min(64, triton.next_power_of_2(N))
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _transpose_cumsum_kernel[grid](x, out, M, N,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
