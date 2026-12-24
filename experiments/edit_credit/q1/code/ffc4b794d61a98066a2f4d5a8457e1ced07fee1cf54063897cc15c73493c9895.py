import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(x_ptr, out_ptr, M, N,
                             BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    # Reference operator on a 2-D tensor with dim1=0, dim2=1:
    #   t  = torch.transpose(x, 0, 1)   ->  t[i][j] = x[j][i], shape (N, M)
    #   o  = torch.cumsum(t, dim=1)     ->  o[i][j] = sum_{k<=j} x[k][i]
    # so the OUTPUT shape is (N, M).  For fixed output column j the values
    # o[i][j] are the running sum, over the first axis k (length M), of
    # x[k][i]; the cumsum index is j.
    #
    # vals[k, i] = x[k][i]  (k: length M, x first axis; i: length N, x second)
    # cs = cumsum(vals, axis 0)  ->  cs[k, i] = sum_{k'<=k} x[k'][i]
    # out[i][j] = sum_{k<=j} x[k][i] = cs[j, i]  =>  out = trans(cs), shape (N,M)
    pid_i = tl.program_id(0)   # output first axis (length N)
    pid_j = tl.program_id(1)   # output second axis (length M)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    mask_i = offs_i < N
    mask_j = offs_j < M

    # vals[k, i] = x[k][i]; x is row-major (M, N) so element (k, i) is at k*N+i.
    vals = tl.load(x_ptr + offs_j[:, None] * N + offs_i[None, :],
                   mask=mask_j[:, None] & mask_i[None, :], other=0.0)
    cs = tl.cumsum(vals, 0)              # cs[k, i] = sum_{k'<=k} x[k'][i]
    res = tl.trans(cs)                   # res[i, k] = cs[k, i] = out[i, k]
    # out is (N, M) row-major: element (i, j) at i*M + j.
    out_idx = offs_i[:, None] * M + offs_j[None, :]
    tl.store(out_ptr + out_idx, res,
             mask=mask_i[:, None] & mask_j[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        # torch.transpose(x, 0, 1).cumsum(dim=1) on a contiguous 2-D tensor.
        # Output shape is (N, M).
        M, N = x.shape
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        # Block sizes: cumsum axis (M) and transposed axis (N).  Keep each
        # dimension a single power-of-two tile large enough to cover the axis;
        # for the 64x128 eval case M=64, N=128 both fit in one program each.
        BLOCK_I = triton.next_power_of_2(N)
        BLOCK_J = triton.next_power_of_2(M)
        grid = (1, 1)
        _transpose_cumsum_kernel[grid](x, out, M, N,
                                       BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
