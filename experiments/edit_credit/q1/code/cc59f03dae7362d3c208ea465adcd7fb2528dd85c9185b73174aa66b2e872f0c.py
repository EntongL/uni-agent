import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_count_nonzero_kernel(
    x_ptr, y_ptr, out_ptr,
    B, K, M, DIM,
    BK: tl.constexpr, BM: tl.constexpr,
):
    pid_b = tl.program_id(0)
    rk = tl.arange(0, BK)
    rm = tl.arange(0, BM)
    rk_valid = rk < K
    rm_valid = rm < M
    xmv = rk_valid[:, None] & rm_valid[None, :]
    ymv = rk_valid[None, :] & rm_valid[:, None]
    xrow = x_ptr + pid_b * K * M + rk[:, None] * M + rm[None, :]
    yrow = y_ptr + pid_b * K * M + rk[None, :] * M + rm[:, None]
    X = tl.load(xrow, mask=xmv, other=0.0)
    Y = tl.load(yrow, mask=ymv, other=0.0)
    Cnz = tl.where(X * Y != 0, 1, 0)
    if DIM == 2:
        cnt = tl.sum(Cnz, 1)
        op = out_ptr + pid_b * M + rm
        tl.store(op, cnt.to(out_ptr.dtype.element_ty), mask=rm_valid)
    else:
        cnt = tl.sum(Cnz, 0)
        op = out_ptr + pid_b * K + rk
        tl.store(op, cnt.to(out_ptr.dtype.element_ty), mask=rk_valid)


@triton.jit
def _bmm_count_nonzero_b_kernel(
    x_ptr, y_ptr, out_ptr,
    B, K, M,
    BK: tl.constexpr, BM: tl.constexpr,
):
    rk = tl.arange(0, BK)
    rm = tl.arange(0, BM)
    rk_valid = rk < K
    rm_valid = rm < M
    cnt = tl.zeros((BK, BM), dtype=tl.int32)
    for b in range(0, B):
        xmv = rk_valid[:, None] & rm_valid[None, :]
        ymv = rk_valid[None, :] & rm_valid[:, None]
        xrow = x_ptr + b * K * M + rk[:, None] * M + rm[None, :]
        yrow = y_ptr + b * K * M + rk[None, :] * M + rm[:, None]
        X = tl.load(xrow, mask=xmv, other=0.0)
        Y = tl.load(yrow, mask=ymv, other=0.0)
        cnt += tl.where(X * Y != 0, 1, 0)
    op = out_ptr + rk * M + rm
    tl.store(op, cnt.to(out_ptr.dtype.element_ty), mask=rk_valid[:, None] & rm_valid[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        B, K, M = x.shape
        dim = self.dim
        odt = x.dtype
        BM = triton.next_power_of_2(M)
        BK = triton.next_power_of_2(K)
        if dim == 0:
            out = torch.empty((K, M), device=x.device, dtype=odt)
            _bmm_count_nonzero_b_kernel[(1,)](
                x, y, out, B, K, M, BK=BK, BM=BM)
        elif dim == 2:
            out = torch.empty((B, M), device=x.device, dtype=odt)
            _bmm_count_nonzero_kernel[(B,)](
                x, y, out, B, K, M, dim, BK=BK, BM=BM)
        else:
            out = torch.empty((B, K), device=x.device, dtype=odt)
            _bmm_count_nonzero_kernel[(B,)](
                x, y, out, B, K, M, dim, BK=BK, BM=BM)
        return out
