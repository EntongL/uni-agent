import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_count_nonzero_kernel(
    x_ptr, y_ptr, out_ptr,
    K, M, N,
    BK: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr,
    REDUCE_K: tl.constexpr,
):
    # x: (B, K, M)  y: (B, M, N)
    # P[b,i,k] = sum_j x[b,i,j]*y[b,j,k]
    # count_nonzero(P, dim=2) -> (B, K)  REDUCE_K=True
    # count_nonzero(P, dim=1) -> (B, N)  REDUCE_K=False
    pid_b = tl.program_id(0)
    rk = tl.arange(0, BK)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk_valid = rk < K
    rm_valid = rm < M
    rn_valid = rn < N

    # X: (BK, BM) ; Y: (BM, BN) -> P: (BK, BN)
    xv = rk_valid[:, None] & rm_valid[None, :]
    yv = rm_valid[:, None] & rn_valid[None, :]
    X = tl.load(x_ptr + pid_b * K * M + rk[:, None] * M + rm[None, :],
                mask=xv, other=0.0)
    Y = tl.load(y_ptr + pid_b * M * N + rm[:, None] * N + rn[None, :],
                mask=yv, other=0.0)
    # P[i,k] = sum_j X[i,j] * Y[j,k]
    P = tl.sum(X[:, :, None] * Y[None, :, :], 1)

    nz = (P != 0).to(tl.int32)
    if REDUCE_K:
        cnt = tl.sum(nz, 1)
        op = out_ptr + pid_b * K + rk
        tl.store(op, cnt.to(out_ptr.dtype.element_ty), mask=rk_valid)
    else:
        cnt = tl.sum(nz, 0)
        op = out_ptr + pid_b * N + rn
        tl.store(op, cnt.to(out_ptr.dtype.element_ty), mask=rn_valid)


def _bmm_count_nonzero_launch(x, y, dim, odt):
    B, K, M = x.shape
    N = y.shape[2]
    BK = triton.next_power_of_2(K)
    BN = triton.next_power_of_2(N)
    BM = triton.next_power_of_2(M)
    if dim == 2:
        out = torch.empty((B, K), device=x.device, dtype=odt)
        _bmm_count_nonzero_kernel[(B,)](x, y, out, K, M, N,
                                        BK=BK, BN=BN, BM=BM, REDUCE_K=True)
    elif dim == 1:
        out = torch.empty((B, N), device=x.device, dtype=odt)
        _bmm_count_nonzero_kernel[(B,)](x, y, out, K, M, N,
                                        BK=BK, BN=BN, BM=BM, REDUCE_K=False)
    else:
        raise ValueError("dim must be 1 or 2 for bmm count_nonzero")
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        odt = torch.int64
        return _bmm_count_nonzero_launch(x, y, self.dim, odt)
