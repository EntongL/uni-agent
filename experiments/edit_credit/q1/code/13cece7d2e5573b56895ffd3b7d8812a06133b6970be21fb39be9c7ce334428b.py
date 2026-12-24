import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_kernel(
    X_ptr, Y_ptr, C_ptr,
    x_batch_stride, x_m_stride, x_k_stride,
    y_batch_stride, y_k_stride, y_n_stride,
    c_batch_stride, c_m_stride, c_n_stride,
    M, N, K,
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

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=X_ptr.dtype.element_ty)
    for k in range(0, K, BK):
        k_mask = (k + offs_k) < K
        a = tl.load(x_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(y_ptrs, mask=k_mask[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BK * x_k_stride
        y_ptrs += BK * y_k_stride

    c_ptrs = C_ptr + pid_b * c_batch_stride + offs_m[:, None] * c_m_stride + offs_n[None, :] * c_n_stride
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _cnz_dim2(C_ptr, O_ptr, M, N,
              o_b_stride, o_m_stride,
              c_b_stride, c_m_stride, c_n_stride,
              BM: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    cnt = tl.zeros((BM,), dtype=tl.int64)
    for n in range(0, N):
        vals = tl.load(C_ptr + pid_b * c_b_stride + offs_m * c_m_stride + n * c_n_stride,
                       mask=offs_m < M, other=0.0)
        cnt += (vals != 0).to(tl.int64)
    tl.store(O_ptr + pid_b * o_b_stride + offs_m * o_m_stride, cnt, mask=offs_m < M)


@triton.jit
def _cnz_dim1(C_ptr, O_ptr, M, N,
              o_b_stride, o_n_stride,
              c_b_stride, c_m_stride, c_n_stride,
              BN: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    cnt = tl.zeros((BN,), dtype=tl.int64)
    for m in range(0, M):
        vals = tl.load(C_ptr + pid_b * c_b_stride + m * c_m_stride + offs_n * c_n_stride,
                       mask=offs_n < N, other=0.0)
        cnt += (vals != 0).to(tl.int64)
    tl.store(O_ptr + pid_b * o_b_stride + offs_n * o_n_stride, cnt, mask=offs_n < N)


@triton.jit
def _cnz_dim0(C_ptr, O_ptr, B, M, N,
              o_m_stride, o_n_stride,
              c_b_stride, c_m_stride, c_n_stride,
              BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    cnt = tl.zeros((BM, BN), dtype=tl.int64)
    for b in range(0, B):
        vals = tl.load(C_ptr + b * c_b_stride + offs_m[:, None] * c_m_stride + offs_n[None, :] * c_n_stride,
                       mask=(offs_m < M)[:, None] & (offs_n < N)[None, :], other=0.0)
        cnt += (vals != 0).to(tl.int64)
    mask = (offs_m < M)[:, None] & (offs_n < N)[None, :]
    tl.store(O_ptr + offs_m[:, None] * o_m_stride + offs_n[None, :] * o_n_stride, cnt, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = list(tensor_shape)
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape
        dev = x.device

        BM = max(16, triton.next_power_of_2(M))
        BN = max(16, triton.next_power_of_2(N))
        BK = 16

        C = torch.empty((B, M, N), device=dev, dtype=x.dtype)
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN, B)
        _bmm_kernel[grid](
            x, y, C,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(2), y.stride(1),
            C.stride(0), C.stride(1), C.stride(2),
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )

        dim = self.dim
        if dim == 2:
            out = torch.empty((B, M), device=dev, dtype=torch.int64)
            bm = max(16, triton.next_power_of_2(M))
            _cnz_dim2[(M + bm - 1) // bm, B](
                C, out, M, N,
                out.stride(0), out.stride(1),
                C.stride(0), C.stride(1), C.stride(2),
                BM=bm,
            )
        elif dim == 1:
            out = torch.empty((B, N), device=dev, dtype=torch.int64)
            bn = max(16, triton.next_power_of_2(N))
            _cnz_dim1[(N + bn - 1) // bn, B](
                C, out, M, N,
                out.stride(0), out.stride(1),
                C.stride(0), C.stride(1), C.stride(2),
                BN=bn,
            )
        else:
            out = torch.empty((M, N), device=dev, dtype=torch.int64)
            bm = max(16, triton.next_power_of_2(M))
            bn = max(16, triton.next_power_of_2(N))
            _cnz_dim0[(M + bm - 1) // bm, (N + bn - 1) // bn](
                C, out, B, M, N,
                out.stride(0), out.stride(1),
                C.stride(0), C.stride(1), C.stride(2),
                BM=bm, BN=bn,
            )
        return out
