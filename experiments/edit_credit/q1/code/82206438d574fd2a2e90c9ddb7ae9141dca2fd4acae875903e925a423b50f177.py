import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_count_nonzero_m_kernel(x_ptr, y_ptr, out_ptr, B, K, M,
                                BK: tl.constexpr, BM: tl.constexpr,
                                EVEN_K: tl.constexpr, EVEN_M: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rk = tl.arange(0, BK)
    rm_valid = rm < M
    rk_valid = rk < K
    if EVEN_K:
        xmv = rm_valid[None, :]
        ymv = rm_valid[:, None]
    else:
        xmv = rm_valid[None, :] & rk_valid[:, None]
        ymv = rm_valid[:, None] & rk_valid[None, :]
    xrow = x_ptr + pid_b * K * M + rk[:, None] * M + rm[None, :]
    yrow = y_ptr + pid_b * K * M + rk[None, :] * M + rm[:, None]
    xk = tl.load(xrow, mask=xmv, other=0.0)
    yk = tl.load(yrow, mask=ymv, other=0.0)
    C = xk * yk
    cnt = tl.sum(tl.where(C != 0, 1, 0), 0)
    op = out_ptr + pid_b * M + rm
    tl.store(op, cnt.to(out_ptr.dtype.element_ty), mask=rm_valid)


@triton.jit
def _bmm_count_nonzero_k_kernel(x_ptr, y_ptr, out_ptr, B, K, M,
                                BK: tl.constexpr, BM: tl.constexpr,
                                EVEN_K: tl.constexpr, EVEN_M: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rk = tl.arange(0, BK)
    rm_valid = rm < M
    rk_valid = rk < K
    if EVEN_K:
        xmv = rm_valid[None, :]
        ymv = rm_valid[:, None]
    else:
        xmv = rm_valid[None, :] & rk_valid[:, None]
        ymv = rm_valid[:, None] & rk_valid[None, :]
    xrow = x_ptr + pid_b * K * M + rk[:, None] * M + rm[None, :]
    yrow = y_ptr + pid_b * K * M + rk[None, :] * M + rm[:, None]
    xk = tl.load(xrow, mask=xmv, other=0.0)
    yk = tl.load(yrow, mask=ymv, other=0.0)
    C = xk * yk
    cnt = tl.sum(tl.where(C != 0, 1, 0), 1)
    op = out_ptr + pid_b * K + rk
    tl.store(op, cnt.to(out_ptr.dtype.element_ty), mask=rk_valid)


@triton.jit
def _bmm_count_nonzero_b_kernel(x_ptr, y_ptr, out_ptr, B, K, M,
                                BK: tl.constexpr, BM: tl.constexpr,
                                EVEN_K: tl.constexpr, EVEN_M: tl.constexpr):
    pid_m = tl.program_id(0)
    rm = pid_m * BM + tl.arange(0, BM)
    rk = tl.arange(0, BK)
    rm_valid = rm < M
    rk_valid = rk < K
    if EVEN_K:
        xmv = rm_valid[None, :]
        ymv = rm_valid[:, None]
    else:
        xmv = rm_valid[None, :] & rk_valid[:, None]
        ymv = rm_valid[:, None] & rk_valid[None, :]
    cnt = tl.zeros((BM,), dtype=tl.int32)
    for b in range(0, B):
        xrow = x_ptr + b * K * M + rk[:, None] * M + rm[None, :]
        yrow = y_ptr + b * K * M + rk[None, :] * M + rm[:, None]
        xk = tl.load(xrow, mask=xmv, other=0.0)
        yk = tl.load(yrow, mask=ymv, other=0.0)
        C = xk * yk
        cnt += tl.sum(tl.where(C != 0, 1, 0), 0)
    op = out_ptr + rm
    tl.store(op, cnt.to(out_ptr.dtype.element_ty), mask=rm_valid)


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
        EVEN_K = (K == BK)
        EVEN_M = (M == BM)
        if dim == 2:
            out = torch.empty((B, M), device=x.device, dtype=odt)
            _bmm_count_nonzero_m_kernel[(triton.cdiv(M, BM), B)](
                x, y, out, B, K, M, BK=BK, BM=BM, EVEN_K=EVEN_K, EVEN_M=EVEN_M)
        elif dim == 1:
            out = torch.empty((B, K), device=x.device, dtype=odt)
            _bmm_count_nonzero_k_kernel[(triton.cdiv(M, BM), B)](
                x, y, out, B, K, M, BK=BK, BM=BM, EVEN_K=EVEN_K, EVEN_M=EVEN_M)
        else:
            out = torch.empty((B,), device=x.device, dtype=odt)
            _bmm_count_nonzero_b_kernel[(triton.cdiv(M, BM),)](
                x, y, out, B, K, M, BK=BK, BM=BM, EVEN_K=EVEN_K, EVEN_M=EVEN_M)
        return out
