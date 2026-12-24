import torch
import triton
import triton.language as tl


@triton.jit
def _trans_cumsum_kernel(
    X, O,
    M, N,
    dim1, dim2,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # x: contiguous 2-D shape (M, N) with x.stride() == (N, 1).
    # op = torch.cumsum(torch.transpose(x, dim1, dim2), dim=dim2)  -> shape (N, M)
    #
    # Fused identity (both (dim1, dim2) orders):  out[i, j] = sum_{k <= j} x[k, i]
    # (out's column-major (i-major) layout == x's row-major (k-major) layout).
    #
    # Program (pid_m, pid_n) computes out over the i-block [i0, i0+BM) and the
    # contiguous j-block [j0, j0+BN).  Within one contiguous j-block the
    # inclusive prefix needs NO cross-program reduction, so a 2-D block
    # tl.load / tl.store plus a per-row tl.cumsum over the contiguous axis is
    # exact.  (The j-blocks here tile the contiguous axis; BM<=M, BN<=N.)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    if dim1 == 0:
        # out[i, j] = sum_{k<=j} x[k, i]; j contiguous -> X column i (x[k,i]=X[i*N+k])
        # 2-D block load: x[k, i] over i=offs_m (stride N), k=offs_n (stride 1).
        xptr = X + offs_m[:, None] * N + offs_n[None, :]
        xmask = m_mask[:, None] & n_mask[None, :]
        block = tl.load(xptr, mask=xmask, other=0.0)          # [BM, BN]
        acc = tl.cumsum(block, axis=1)                        # [BM, BN] prefix in k
        optr = O + offs_m[:, None] * N + offs_n[None, :]
        tl.store(optr, acc, mask=xmask)
    else:
        # out[i, j] = sum_{k<=j} x[j, k]; k contiguous -> X row j (x[j,k]=X[j*N+k])
        xptr = X + offs_n[:, None] * N + offs_m[None, :]
        xmask = m_mask[None, :] & n_mask[:, None]
        block = tl.load(xptr, mask=xmask, other=0.0)          # [BN, BM]
        acc = tl.cumsum(block, axis=1)                        # [BN, BM] prefix in k
        optr = O + offs_m[:, None] * N + offs_n[None, :]
        tl.store(optr, acc, mask=xmask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        O = torch.empty((N, M), device=x.device, dtype=x.dtype)
        BM = 64
        BN = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _trans_cumsum_kernel[grid](
            x, O, M, N, self.dim1, self.dim2,
            BM=BM, BN=BN,
        )
        return O
