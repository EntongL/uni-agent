import torch
import triton
import triton.language as tl


# Per (b, m) row: C[b, m, :] = x[b, m, :] @ y[b, :, :], then count nonzero over K.
@triton.jit
def _row_nonzero_kernel(
    x_ptr, y_ptr, rows_ptr,
    B, M, N, K,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    b = tl.program_id(0)
    m = tl.program_id(1)

    x_row = x_ptr + (b * M + m) * N
    y_base = y_ptr + b * N * K

    acc = tl.zeros((BK,), dtype=x_ptr.dtype.element_ty)
    k_off = tl.arange(0, BK)
    k_mask = k_off < K
    for n_start in range(0, N, BN):
        n_off = n_start + tl.arange(0, BN)
        n_mask = n_off < N
        xv = tl.load(x_row + n_off, mask=n_mask, other=0.0)  # (BN,)
        y_ptrs = y_base + n_off[:, None] * K + k_off[None, :]
        yv = tl.load(y_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)  # (BN, BK)
        acc += tl.sum(xv[:, None] * yv, 0)  # (BK,)

    nz = tl.sum(((acc != 0) & k_mask).to(tl.int32), 0)
    tl.store(rows_ptr + b * M + m, nz)


@triton.jit
def _reduce_dim1_kernel(rows_ptr, out_ptr, M, M_pow: tl.constexpr):
    # out[b] = sum_m rows[b, m]
    b = tl.program_id(0)
    m_off = tl.arange(0, M_pow)
    v = tl.load(rows_ptr + b * M + m_off, mask=m_off < M, other=0).to(tl.int32)
    s = tl.sum(v, 0)
    tl.store(out_ptr + b, s)


@triton.jit
def _reduce_dim0_kernel(rows_ptr, out_ptr, B, M, M_pow: tl.constexpr):
    # out[0] = sum over all b, m
    acc = tl.zeros((M_pow,), dtype=tl.int32)
    m_off = tl.arange(0, M_pow)
    for b in range(B):
        v = tl.load(rows_ptr + b * M + m_off, mask=m_off < M, other=0).to(tl.int32)
        acc += v
    s = tl.sum(acc, 0)
    tl.store(out_ptr, s)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        B, M, N = x.shape
        K = y.shape[2]
        dev = x.device

        BN = max(triton.next_power_of_2(N), 1)
        BK = max(triton.next_power_of_2(K), 1)
        Mp = max(triton.next_power_of_2(M), 1)

        rows = torch.empty((B, M), device=dev, dtype=torch.int32)
        _row_nonzero_kernel[(B, M)](x, y, rows, B, M, N, K, BN=BN, BK=BK)

        dim = self.dim
        if dim == 2:
            return rows.to(torch.int64)
        elif dim == 1:
            out = torch.empty((B,), device=dev, dtype=torch.int32)
            _reduce_dim1_kernel[(B,)](rows, out, M, Mp)
            return out.to(torch.int64)
        else:  # dim == 0
            out = torch.empty((1,), device=dev, dtype=torch.int32)
            _reduce_dim0_kernel[(1,)](rows, out, B, M, Mp)
            return out.to(torch.int64)
