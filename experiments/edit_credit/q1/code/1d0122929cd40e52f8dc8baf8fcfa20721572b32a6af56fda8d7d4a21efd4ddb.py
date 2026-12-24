import torch
import triton
import triton.language as tl


@triton.jit
def _full_bmm_nonzero_kernel(
    X_ptr, Y_ptr, C_ptr,
    x_batch_stride, x_m_stride, x_k_stride,
    y_batch_stride, y_k_stride, y_n_stride,
    c_batch_stride, c_m_stride, c_n_stride,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X_ptr + pid_b * x_batch_stride + offs_m[:, None] * x_m_stride + offs_k[None, :] * x_k_stride
    y_ptrs = Y_ptr + pid_b * y_batch_stride + offs_k[:, None] * y_k_stride + offs_n[None, :] * y_n_stride

    acc = tl.zeros((BM, BN), dtype=X_ptr.dtype.element_ty)
    for _ in range(0, BK):
        a = tl.load(x_ptrs)
        b = tl.load(y_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BK * x_k_stride
        y_ptrs += BK * y_k_stride

    nz = tl.sum((acc != 0).to(tl.int32), 1)
    c_ptrs = C_ptr + pid_b * c_batch_stride + offs_m * c_m_stride + offs_n[0] * c_n_stride
    tl.store(c_ptrs, nz)


@triton.jit
def _rowcol_bmm_nonzero_kernel(
    X_ptr, Y_ptr, C_ptr,
    x_batch_stride, x_m_stride, x_k_stride,
    y_batch_stride, y_k_stride, y_n_stride,
    c_batch_stride, c_off_stride,
    M, N,
    ROWMODE: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)

    offs_k = tl.arange(0, BK)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=X_ptr.dtype.element_ty)

    if ROWMODE:
        for m0 in range(0, M, BM):
            om = m0 + offs_m
            a_ptrs = X_ptr + pid_b * x_batch_stride + om[:, None] * x_m_stride + offs_k[None, :] * x_k_stride
            a = tl.load(a_ptrs, mask=om[:, None] < M, other=0.0)
            for n0 in range(0, N, BN):
                on = n0 + offs_n
                b_ptrs = Y_ptr + pid_b * y_batch_stride + offs_k[:, None] * y_k_stride + on[None, :] * y_n_stride
                b = tl.load(b_ptrs, mask=on[None, :] < N, other=0.0)
                acc += tl.dot(a, b)
    else:
        for n0 in range(0, N, BN):
            on = n0 + offs_n
            b_ptrs = Y_ptr + pid_b * y_batch_stride + offs_k[:, None] * y_k_stride + on[None, :] * y_n_stride
            b = tl.load(b_ptrs, mask=on[None, :] < N, other=0.0)
            for m0 in range(0, M, BM):
                om = m0 + offs_m
                a_ptrs = X_ptr + pid_b * x_batch_stride + om[:, None] * x_m_stride + offs_k[None, :] * x_k_stride
                a = tl.load(a_ptrs, mask=om[:, None] < M, other=0.0)
                acc += tl.dot(a, b)

    nz = tl.sum((acc != 0).to(tl.int32), 0)
    if ROWMODE:
        tidx = pid_t + offs_m
        c_ptrs = C_ptr + pid_b * c_batch_stride + tidx * c_off_stride
        tl.store(c_ptrs, nz, mask=tidx < M)
    else:
        tidx = pid_t + offs_n
        c_ptrs = C_ptr + pid_b * c_batch_stride + tidx * c_off_stride
        tl.store(c_ptrs, nz, mask=tidx < N)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = list(tensor_shape)
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape

        if self.dim == 2:
            C = torch.empty((B, M, N), device=x.device, dtype=torch.int64)
            BM = min(32, max(16, M))
            BN = min(32, max(16, N))
            grid = ((M + BM - 1) // BM, (N + BN - 1) // BN, B)
            _full_bmm_nonzero_kernel[grid](
                x, y, C,
                x.stride(0), x.stride(1), x.stride(2),
                y.stride(0), y.stride(2), y.stride(1),
                C.stride(0), C.stride(1), C.stride(2),
                BM=BM, BN=BN, BK=K,
            )
            return C

        C = torch.empty((B, M), device=x.device, dtype=torch.int64) if self.dim == 0 else torch.empty((B, N), device=x.device, dtype=torch.int64)
        BM = 16
        BN = 16
        if self.dim == 0:
            grid = (B, (M + BM - 1) // BM)
            _rowcol_bmm_nonzero_kernel[grid](
                x, y, C,
                x.stride(0), x.stride(1), x.stride(2),
                y.stride(0), y.stride(2), y.stride(1),
                C.stride(0), 1,
                M, N,
                ROWMODE=True, BM=BM, BN=BN, BK=K,
            )
        else:
            grid = (B, (N + BN - 1) // BN)
            _rowcol_bmm_nonzero_kernel[grid](
                x, y, C,
                x.stride(0), x.stride(2), x.stride(1),
                y.stride(0), y.stride(1), y.stride(2),
                C.stride(0), 1,
                M, N,
                ROWMODE=False, BM=BM, BN=BN, BK=K,
            )
        return C
